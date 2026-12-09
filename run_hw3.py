import argparse, gc, json, os, re, subprocess, sys, tarfile, time, traceback, zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
import torch
from huggingface_hub import hf_hub_download
from solution import *

OUT=Path('results');OUT.mkdir(exist_ok=True)

def save(name,obj):
    p=OUT/name;p.write_text(json.dumps(obj,ensure_ascii=False,indent=2));return p

def fetch(url,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.stat().st_size:return path
    for attempt in range(4):
        try:
            with requests.get(url,stream=True,timeout=(30,180)) as response:
                response.raise_for_status()
                with Path(str(path)+'.part').open('wb') as f:
                    for block in response.iter_content(4*1024*1024):f.write(block)
            Path(str(path)+'.part').replace(path);return path
        except Exception:
            if attempt==3:raise
            time.sleep(2**attempt)

def prepare_data():
    manifest=OUT/'asr_samples.json'
    if manifest.exists():return json.loads(manifest.read_text())
    path=fetch('https://openslr.elda.org/resources/12/dev-clean.tar.gz','data/dev-clean.tar.gz')
    print('Extracting LibriSpeech dev-clean',flush=True)
    with tarfile.open(path) as tar:
        root=Path('data').resolve()
        for m in tar.getmembers():
            target=(root/m.name).resolve()
            assert target==root or root in target.parents
            assert not m.issym() and not m.islnk()
        tar.extractall('data')
    root=Path('data/LibriSpeech/dev-clean');transcripts={}
    for p in root.rglob('*.trans.txt'):
        for line in p.read_text().splitlines():
            key,text=line.split(' ',1);transcripts[key]=text
    rows=[dict(audio_path=str(p.resolve()),transcript=transcripts[p.stem]) for p in sorted(root.rglob('*.flac'))]
    save('asr_samples.json',rows);return rows

def qa_stage(n):
    if (OUT/'instruct_data.json').exists():return
    rows=prepare_data()[:n]
    generator=QADataGeneratorHF()
    responses=generator.generate_batch([r['transcript'] for r in rows])
    good=[];bad=[]
    for row,response in zip(rows,responses):
        (good if check_response(response) else bad).append(dict(row,**response))
    assert len(good)>=10,f'Only {len(good)} usable samples; inspect generated/rejected samples'
    save('instruct_data.json',good);save('rejected_samples.json',bad)
    print('QA examples:',json.dumps(good[:3],indent=2),flush=True)
    del generator;gc.collect();torch.cuda.empty_cache()

def to_gpu(model):
    return model.to(device=DEVICE,dtype=torch.bfloat16).eval()

def overfit_stage(max_steps):
    if (OUT/'overfit_metrics.json').exists():
        old=json.loads((OUT/'overfit_metrics.json').read_text())
        if old['best_loss']<.2:return
    model=to_gpu(AudioLLM(ModelConfig()))
    extractor=WhisperFeatureExtractor.from_pretrained(model.model_config.whisper_model)
    ds=AudioInstructDataset(OUT/'instruct_data.json',model.tokenizer,extractor,num_samples=10,max_length=1024)
    batch=collate([ds[i] for i in range(len(ds))],model.tokenizer.pad_token_id)
    batch={k:v.to(DEVICE) for k,v in batch.items()}
    assert (batch['labels']!=-100).any()
    save('dataset_example.json',dict(input_ids=batch['input_ids'][0].tolist(),labels=batch['labels'][0].tolist(),
         supervised_text=model.tokenizer.decode(batch['labels'][0][batch['labels'][0]!=-100].tolist())))
    # Whisper is frozen: cache its outputs once. LLM remains in the graph to
    # propagate gradients into the adapter, even though its own weights freeze.
    with torch.no_grad():
        features=model.whisper_encoder(batch['audio_values'].to(torch.bfloat16)).last_hidden_state.detach()
        text=model.text_embeddings(batch['input_ids']).detach()
    optimizer=torch.optim.AdamW(model.audio_adapter.parameters(),lr=1e-3,weight_decay=0)
    history=[];best=float('inf')
    def loss_forward():
        audio=model.audio_adapter(features)
        x,y=model.insert_audio_embeds(audio,text,batch['input_ids'],batch['labels'],model.audio_token_id)
        mask=expand_mask(batch['attention_mask'],batch['input_ids'],model.audio_token_id,audio.size(1))
        return model.llm(inputs_embeds=x,attention_mask=mask,labels=y,use_cache=False).loss
    start=time.time()
    with (OUT/'overfit.log').open('a') as log:
        for step in range(1,max_steps+1):
            model.audio_adapter.train();optimizer.zero_grad(set_to_none=True)
            loss=loss_forward();assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.audio_adapter.parameters(),1)
            optimizer.step()
            if step==1 or step%10==0 or step==max_steps:
                model.audio_adapter.eval()
                with torch.no_grad():evaluation=float(loss_forward())
                row=dict(step=step,train_loss=float(loss),eval_loss=evaluation,elapsed=time.time()-start)
                history.append(row);line=json.dumps(row);print(line,flush=True);log.write(line+'\n');log.flush()
                if evaluation<best:
                    best=evaluation
                    torch.save(dict(adapter=model.audio_adapter.state_dict(),config=model.model_config.__dict__,step=step,loss=best),OUT/'overfit_adapter.pt')
                save('overfit_history.json',history)
                save('overfit_metrics.json',dict(best_loss=best,steps=step,num_samples=len(ds),target_reached=best<.2))
                if best<.2:break
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.plot([r['step'] for r in history],[r['eval_loss'] for r in history],label='eval loss on the 10 training samples')
    plt.axhline(.2,color='red',linestyle='--');plt.xlabel('Step');plt.ylabel('Loss');plt.legend();plt.tight_layout();plt.savefig(OUT/'overfit_loss.png');plt.close()
    print('OVERFIT best_loss:',best,flush=True)
    del model;gc.collect();torch.cuda.empty_cache()

def api_rows(offset,length=100,where=None):
    endpoint='filter' if where else 'rows'
    params=dict(dataset='mistralai/mmlu_speech',config='default',split='test',offset=offset,length=length)
    if where:params['where']=where
    for attempt in range(5):
        try:
            response=requests.get('https://datasets-server.huggingface.co/'+endpoint,params=params,timeout=120)
            if response.status_code==422 and 'Scan size limit exceeded' in response.text and length>1:
                half=length//2
                print(f'MMLU metadata: splitting offset={offset}, length={length}',flush=True)
                first=api_rows(offset,half,where)
                if offset+half>=first['num_rows_total']:return first
                second=api_rows(offset+half,length-half,where)
                return {**first,'rows':first['rows']+second['rows'],'partial':first.get('partial',False) or second.get('partial',False)}
            response.raise_for_status()
            return response.json()
        except Exception:
            if attempt==4:raise
            time.sleep(2**attempt)

def mmlu_metadata():
    # The viewer returns metadata and links, not the 22 GB audio dataset.
    where='"category"=\'high_school_psychology\''
    try:
        first=api_rows(0,100,where)
        if not first.get('partial',False) and first['num_rows_total']>0:
            rows=first['rows']
            for offset in range(100,first['num_rows_total'],100):rows+=api_rows(offset,100,where)['rows']
            return rows
    except Exception as e:print('Filtered metadata unavailable:',str(e),flush=True)
    print('Fetching metadata only; audio downloaded only for requested category',flush=True)
    first=api_rows(0);rows=first['rows']
    with ThreadPoolExecutor(max_workers=8) as pool:
        for page in pool.map(api_rows,range(100,first['num_rows_total'],100)):rows.extend(page['rows'])
    return [r for r in rows if r['row']['category']=='high_school_psychology']

def get_mmlu(limit):
    from huggingface_hub import HfFileSystem, list_repo_files
    import pyarrow.parquet as pq
    category='high_school_psychology'
    repo='mistralai/mmlu_speech'
    cache=OUT/'mmlu_parquet_selection.json'
    fs=HfFileSystem()
    if cache.exists():
        selection=json.loads(cache.read_text())
    else:
        files=sorted(x for x in list_repo_files(repo,repo_type='dataset') if x.endswith('.parquet') and x.startswith('data/test-'))
        assert files,'No test Parquet files found'
        selection=[];absolute_offset=0
        for index,name in enumerate(files):
            print(f'MMLU: scanning category column only {index+1}/{len(files)}: {name}',flush=True)
            # Small read-ahead blocks avoid caching entire audio shards just
            # to obtain the footer and the tiny category column.
            with fs.open('datasets/'+repo+'/'+name,'rb',block_size=256*1024) as handle:
                parquet=pq.ParquetFile(handle)
                local_offset=0
                for group in range(parquet.num_row_groups):
                    categories=parquet.read_row_group(group,columns=['category']).column('category').to_pylist()
                    indices=[i for i,value in enumerate(categories) if value==category]
                    if indices:
                        selection.append(dict(file=name,group=group,indices=indices,offset=absolute_offset+local_offset))
                    local_offset+=len(categories)
                absolute_offset+=parquet.metadata.num_rows
        assert selection,'Requested category is absent'
        save('mmlu_parquet_selection.json',selection)
    all_count=sum(len(item['indices']) for item in selection)
    target_count=min(limit,all_count) if limit else all_count
    print(f'MMLU: {all_count} category examples found; loading {target_count}',flush=True)
    manifest_path=OUT/'mmlu_manifest.json'
    if manifest_path.exists():
        existing=json.loads(manifest_path.read_text())
        if len(existing)==target_count and all(Path(r['audio_path']).is_file() for r in existing):
            print('Using cached MMLU audio',flush=True)
            return existing
    directory=Path('data/mmlu_psychology');directory.mkdir(parents=True,exist_ok=True)
    rows=[]
    for item in selection:
        if len(rows)>=target_count:break
        indices=item['indices'][:target_count-len(rows)]
        # Audio bytes are read only from row groups that contain the category.
        # Neighboring categories in the same row group may be transferred but
        # are neither saved nor evaluated.
        print(f'MMLU audio row group: {item["file"]}, group {item["group"]}',flush=True)
        with fs.open('datasets/'+repo+'/'+item['file'],'rb',block_size=1024*1024) as handle:
            parquet=pq.ParquetFile(handle)
            table=parquet.read_row_group(item['group'],columns=['audio','answer','category'])
            selected=table.take(indices).to_pylist()
        for local_index,row in zip(indices,selected):
            assert row['category']==category
            absolute_index=item['offset']+local_index
            path=directory/f'{absolute_index}.wav'
            if not path.exists():
                payload=row['audio'].get('bytes')
                if payload is None:
                    audio_path=row['audio'].get('path')
                    assert audio_path,'Audio row has neither bytes nor path'
                    with fs.open('datasets/'+repo+'/'+audio_path,'rb') as audio:payload=audio.read()
                temporary=Path(str(path)+'.part');temporary.write_bytes(payload);temporary.replace(path)
            rows.append(dict(audio_path=str(path),answer=row['answer'],category=category,row_idx=absolute_index))
        del table,selected
        save('mmlu_download_progress.json',dict(downloaded=len(rows),total=target_count))
        print(f'MMLU audio ready: {len(rows)}/{target_count}',flush=True)
    assert len(rows)==target_count,(len(rows),target_count)
    save('mmlu_manifest.json',rows)
    return rows

def eval_stage(limit):
    rows=get_mmlu(limit)
    config=ModelConfig(whisper_model='openai/whisper-medium',llm_model='Qwen/Qwen2.5-1.5B-Instruct',adapter_hidden_dim=1536)
    model=AudioLLM(config)
    ckpt_path=hf_hub_download('malex26/dls-course-model','model.ckpt')
    print('Loading supplied checkpoint:',ckpt_path,flush=True)
    ckpt=torch.load(ckpt_path,map_location='cpu',weights_only=True)
    model.load_state_dict(ckpt,strict=True)
    del ckpt;gc.collect();model=to_gpu(model)
    extractor=WhisperFeatureExtractor.from_pretrained(config.whisper_model)
    # Provided demonstration audios.
    examples=[]
    import gdown
    for name,file_id in [('gagarin_eng.mp3','18-9If-0WZH0cPZ9MpQEwCrABA3BrTKBh'),('gagarin.mp3','1Yv6B3BEMjjmkcK4ogcutyf6gR1QOl3kl')]:
        try:
            if not Path(name).exists():gdown.download(id=file_id,output=name,quiet=False)
            answer=generate(model,get_audio_values(name,extractor),user_prompt=AUDIO_TOKEN+'Answer the question on audio.')
            examples.append(dict(audio_path=name,answer=answer));print('EXAMPLE:',name,answer,flush=True)
        except Exception as e:examples.append(dict(audio_path=name,error=str(e)))
    save('generation_examples.json',examples)
    predictions=[];correct=0
    with (OUT/'mmlu_predictions.jsonl').open('w') as f:
        for i,row in enumerate(rows):
            scores=answer_scores(model,get_audio_values(row['audio_path'],extractor))
            pred='ABCD'[int(np.argmax(scores))]
            match=re.match(r'\s*([ABCD])(?:[.\s:]|$)',str(row['answer']))
            assert match,repr(row['answer'])
            gold=match.group(1);correct+=pred==gold
            record=dict(row_idx=row['row_idx'],pred=pred,gold=gold,log_scores=scores)
            f.write(json.dumps(record)+'\n');f.flush();predictions.append(record)
            if (i+1)%10==0 or i+1==len(rows):
                metrics=dict(accuracy=correct/(i+1),correct=correct,evaluated=i+1,total=len(rows),category='high_school_psychology',full_subset=not bool(limit),completed=i+1==len(rows))
                save('mmlu_metrics.json',metrics);print('MMLU',json.dumps(metrics),flush=True)
    del model;gc.collect();torch.cuda.empty_cache()

def report():
    import html
    fragments=['<h1>AudioLLM: домашняя работа</h1><p>Архитектура: Whisper encoder → MLP-адаптер с subsampling → замороженная LLM. Веса Whisper и LLM заморожены при переобучении; обучается только адаптер.</p>']
    qa=OUT/'instruct_data.json'
    if qa.exists():
        samples=json.loads(qa.read_text());fragments.append(f'<h2>Генерация QA</h2><p>Принято {len(samples)} примеров. Вопрос генерируется по транскрипции; ответ — отдельным вызовом по вопросу и транскрипции. Применяется простая фильтрация формата и отказов; она не гарантирует фактическую корректность.</p><pre>'+html.escape(json.dumps(samples[:3],ensure_ascii=False,indent=2))+'</pre>')
    for file,title in [('tests.json','Тесты вставки эмбеддингов'),('overfit_metrics.json','Переобучение 10 примеров'),('generation_examples.json','Генерация на выданных аудио'),('mmlu_metrics.json','MMLU-Speech')]:
        p=OUT/file
        fragments.append('<h2>'+title+'</h2><pre>'+html.escape(p.read_text() if p.exists() else 'Этап ещё не завершён; результат не заявляется.')+'</pre>')
    if (OUT/'overfit_loss.png').exists():fragments.append('<img style="max-width:650px" src="results/overfit_loss.png">')
    fragments.append('<h2>Метод оценки</h2><p>Вход содержит только аудио и инструкцию. После Answer: оцениваются варианты « A», « B», « C», « D». Для многотокенного варианта суммируются условные log-probabilities всей последовательности. Gold answer используется только после получения prediction. Full subset означает всю доступную категорию, иначе размер ограничен CLI и это явно отражено в метриках.</p><p>Значения loss &lt; 0.2 и accuracy &gt; 0.4 считаются достигнутыми только при наличии соответствующих фактических метрик.</p>')
    Path('report.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:15px/1.5 sans-serif;max-width:900px;margin:40px auto}pre{white-space:pre-wrap;background:#eee;padding:12px}</style>'+''.join(fragments))
    # Embed real outputs in the submission notebook without re-running stages.
    original=Path('audiollm_solution.ipynb')
    if original.exists():
        nb=json.loads(original.read_text())
        for cell in nb['cells']:
            key=cell.get('metadata',{}).get('result_file')
            if key and (OUT/key).exists():
                cell['outputs']=[dict(output_type='stream',name='stdout',text=(OUT/key).read_text().splitlines(True))]
                cell['execution_count']=1
        original.write_text(json.dumps(nb,ensure_ascii=False,indent=1))
    with zipfile.ZipFile('hw3_submission.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ['solution.py','run_hw3.py','test_solution.py','audiollm_solution.ipynb','report.html','requirements.txt','run.sh','README.txt']:
            if Path(name).exists():z.write(name)
        for p in OUT.rglob('*'):
            if p.is_file():z.write(p)
    print('Saved report.html and hw3_submission.zip',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['all','qa','overfit','evaluate','report','tests'],default='all');ap.add_argument('--qa-samples',type=int,default=100);ap.add_argument('--max-steps',type=int,default=500);ap.add_argument('--eval-limit',type=int,default=0);a=ap.parse_args()
    torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(min(8,os.cpu_count() or 1))
    if a.stage!='report':assert torch.cuda.is_available(),'CUDA GPU required for this runner'
    if a.stage in ['tests','all']:subprocess.run([sys.executable,'test_solution.py'],check=True)
    try:
        if a.stage in ['all','qa']:qa_stage(a.qa_samples)
        if a.stage in ['all','overfit']:overfit_stage(a.max_steps)
        if a.stage in ['all','evaluate']:eval_stage(a.eval_limit)
    finally:report()

if __name__=='__main__':main()
