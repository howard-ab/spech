"""AudioLLM homework: QA generation, adapter training and probability evaluation."""
import json, re
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
import torch
from torch import nn
from transformers import AutoTokenizer, AutoModelForCausalLM, WhisperModel, WhisperFeatureExtractor

AUDIO_TOKEN='<|audio_token|>'
BASE_SYSTEM_MESSAGE='You are a helpful assistant. Keep your responses concise — maximum 50 words or 2–3 sentences.'
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'

@dataclass
class ModelConfig:
    whisper_model:str='openai/whisper-small'
    llm_model:str='Qwen/Qwen3-0.6B'
    adapter_hidden_dim:int=1024
    adapter_num_layers:int=2
    adapter_dropout:float=0.1
    subsample_factor:int=4
    freeze_whisper:bool=True
    freeze_llm:bool=True

class AudioAdapter(nn.Module):
    def __init__(self,whisper_dim,llm_dim,hidden_dim=2048,num_layers=2,dropout=.1,subsample_factor=1):
        super().__init__();self.subsample_factor=subsample_factor
        self.input_proj=nn.Linear(whisper_dim*subsample_factor,hidden_dim)
        self.layers=nn.ModuleList([nn.Sequential(nn.LayerNorm(hidden_dim),nn.Linear(hidden_dim,hidden_dim),nn.GELU(),nn.Dropout(dropout)) for _ in range(num_layers-1)])
        self.output_proj=nn.Sequential(nn.LayerNorm(hidden_dim),nn.Linear(hidden_dim,llm_dim))
    def forward(self,x):
        B,T,D=x.shape;s=self.subsample_factor
        if s>1:x=x[:,:T//s*s].reshape(B,T//s,D*s)
        x=self.input_proj(x)
        for layer in self.layers:x=x+layer(x)
        return self.output_proj(x)

def expand_mask(mask,ids,audio_token_id,n_audio):
    rows=[]
    for row,tokens in zip(mask,ids):
        rows.append(torch.cat([row.new_ones(n_audio)*v if int(t)==audio_token_id else v[None] for t,v in zip(tokens,row)]))
    return nn.utils.rnn.pad_sequence(rows,batch_first=True,padding_value=0)

class AudioLLM(nn.Module):
    def __init__(self,config):
        super().__init__();self.model_config=config
        whisper=WhisperModel.from_pretrained(config.whisper_model)
        self.whisper_encoder=whisper.encoder
        self.llm=AutoModelForCausalLM.from_pretrained(config.llm_model,torch_dtype=torch.bfloat16,attn_implementation='sdpa')
        self.tokenizer=AutoTokenizer.from_pretrained(config.llm_model)
        self.tokenizer.add_special_tokens({'additional_special_tokens':[AUDIO_TOKEN]})
        self.audio_token_id=self.tokenizer.convert_tokens_to_ids(AUDIO_TOKEN)
        if self.tokenizer.pad_token is None:self.tokenizer.pad_token=self.tokenizer.eos_token
        self.audio_adapter=AudioAdapter(self.whisper_encoder.config.d_model,self.llm.config.hidden_size,config.adapter_hidden_dim,config.adapter_num_layers,config.adapter_dropout,config.subsample_factor)
        if config.freeze_whisper:self.whisper_encoder.requires_grad_(False)
        if config.freeze_llm:self.llm.requires_grad_(False)
        self.config=self.llm.config
    def get_device(self):return next(self.llm.parameters()).device
    def get_dtype(self):return next(self.llm.parameters()).dtype
    def encode_audio(self,audio_values):
        audio_values=audio_values.to(device=self.get_device(),dtype=next(self.whisper_encoder.parameters()).dtype)
        with torch.set_grad_enabled(not self.model_config.freeze_whisper):
            features=self.whisper_encoder(audio_values).last_hidden_state
        return self.audio_adapter(features)
    def text_embeddings(self,ids):
        # A placeholder is removed before LLM use; do not resize checkpoint weights.
        safe=ids.masked_fill(ids==self.audio_token_id,0)
        return self.llm.get_input_embeddings()(safe)
    @staticmethod
    def insert_audio_embeds(audio_embeds,text_embeds,input_ids,labels,audio_token_id):
        embeds=[];all_labels=[]
        for b in range(len(input_ids)):
            parts=[];labs=[]
            for j,tok in enumerate(input_ids[b]):
                if int(tok)==audio_token_id:
                    parts.append(audio_embeds[b])
                    if labels is not None:labs.append(labels.new_full((audio_embeds.size(1),),-100))
                else:
                    parts.append(text_embeds[b,j:j+1])
                    if labels is not None:labs.append(labels[b,j:j+1])
            embeds.append(torch.cat(parts))
            if labels is not None:all_labels.append(torch.cat(labs))
        return nn.utils.rnn.pad_sequence(embeds,batch_first=True), (nn.utils.rnn.pad_sequence(all_labels,batch_first=True,padding_value=-100) if labels is not None else None)
    def forward(self,audio_values,input_ids,attention_mask=None,labels=None):
        audio=self.encode_audio(audio_values)
        text=self.text_embeddings(input_ids)
        combined,targets=self.insert_audio_embeds(audio,text,input_ids,labels,self.audio_token_id)
        mask=expand_mask(attention_mask,input_ids,self.audio_token_id,audio.size(1)) if attention_mask is not None else None
        return self.llm(inputs_embeds=combined,attention_mask=mask,labels=targets,return_dict=True,use_cache=False)

def create_prompt(tokenizer,instruction,response=None,system_message=BASE_SYSTEM_MESSAGE):
    messages=[{'role':'system','content':system_message},{'role':'user','content':instruction}]
    if response is not None:messages.append({'role':'assistant','content':response})
    return tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=response is None,enable_thinking=False)

def load_audio(path):
    x,sr=sf.read(path,dtype='float32',always_2d=True);x=x.mean(axis=1)
    if sr!=16000:x=librosa.resample(x,orig_sr=sr,target_sr=16000)
    return x

def get_audio_values(audio_path,features_extractor):
    return features_extractor(load_audio(audio_path),sampling_rate=16000,return_tensors='pt').input_features

class AudioInstructDataset(torch.utils.data.Dataset):
    def __init__(self,json_path,tokenizer,feature_extractor,max_length=512,is_generation_set=False,num_samples=None):
        self.data=json.loads(Path(json_path).read_text())[:num_samples]
        self.tokenizer=tokenizer;self.feature_extractor=feature_extractor
        self.max_length=max_length;self.is_generation_set=is_generation_set
    def __len__(self):return len(self.data)
    def __getitem__(self,idx):
        sample=self.data[idx]
        instruction=f"{AUDIO_TOKEN}Based on the given audio, answer the question: {sample['question']}"
        prompt=create_prompt(self.tokenizer,instruction,None)
        prefix=self.tokenizer(prompt,add_special_tokens=False).input_ids
        if self.is_generation_set:ids=prefix
        else:
            # Keep the exact generation prefix and supervise answer + EOS only.
            answer_ids=self.tokenizer(sample['answer']+self.tokenizer.eos_token,add_special_tokens=False).input_ids
            ids=prefix+answer_ids
        labels=torch.tensor(ids).clone();labels[:len(prefix)]=-100
        assert len(ids)<=self.max_length,'Sample too long; increase max_length instead of truncating audio marker/answer'
        return {'audio_values':get_audio_values(sample['audio_path'],self.feature_extractor)[0],
                'input_ids':torch.tensor(ids),'attention_mask':torch.ones(len(ids),dtype=torch.long),'labels':labels}

def collate(items,pad_id):
    return dict(audio_values=torch.stack([x['audio_values'] for x in items]),
        input_ids=nn.utils.rnn.pad_sequence([x['input_ids'] for x in items],batch_first=True,padding_value=pad_id),
        attention_mask=nn.utils.rnn.pad_sequence([x['attention_mask'] for x in items],batch_first=True,padding_value=0),
        labels=nn.utils.rnn.pad_sequence([x['labels'] for x in items],batch_first=True,padding_value=-100))

class QADataGeneratorHF:
    def __init__(self,model_path='Qwen/Qwen2.5-1.5B-Instruct'):
        self.tokenizer=AutoTokenizer.from_pretrained(model_path,padding_side='left')
        self.tokenizer.pad_token=self.tokenizer.eos_token
        self.model=AutoModelForCausalLM.from_pretrained(model_path,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to(DEVICE).eval()
    @torch.inference_mode()
    def _batch(self,prompts):
        texts=[self.tokenizer.apply_chat_template([{'role':'system','content':'Follow the instruction exactly. Answer concisely in English.'},{'role':'user','content':p}],tokenize=False,add_generation_prompt=True) for p in prompts]
        inp=self.tokenizer(texts,return_tensors='pt',padding=True).to(DEVICE)
        out=self.model.generate(**inp,max_new_tokens=96,do_sample=False,pad_token_id=self.tokenizer.pad_token_id)
        return self.tokenizer.batch_decode(out[:,inp.input_ids.size(1):],skip_special_tokens=True)
    def generate_batch(self,transcriptions):
        responses=[]
        for start in range(0,len(transcriptions),8):
            texts=transcriptions[start:start+8]
            questions=self._batch(['Given this transcript, write ONE question answerable solely from its contents. Output only the question.\nTranscript: '+t for t in texts])
            answers=self._batch([f'Transcript: {t}\nQuestion: {q}\nAnswer the question using only the transcript. Output only the short answer.' for t,q in zip(texts,questions)])
            responses.extend(dict(question=q.strip(),answer=a.strip()) for q,a in zip(questions,answers))
            print(f'QA generation {len(responses)}/{len(transcriptions)}',flush=True)
        return responses
    def generate_single(self,transcription):return self.generate_batch([transcription])[0]

def check_response(response):
    if not isinstance(response,dict):return False
    q,a=response.get('question',''),response.get('answer','')
    return (isinstance(q,str) and isinstance(a,str) and 5<len(q)<700 and 0<len(a)<700
            and not any(s in a.lower() for s in ['cannot answer','not mentioned','not provided','as an ai','not enough information']))

@torch.inference_mode()
def generate(model,audio_values,user_prompt='',system_prompt=BASE_SYSTEM_MESSAGE,max_new_tokens=128,**kwargs):
    model.eval()
    if AUDIO_TOKEN not in user_prompt:user_prompt=AUDIO_TOKEN+user_prompt
    text=create_prompt(model.tokenizer,user_prompt,None,system_prompt)
    ids=model.tokenizer(text,return_tensors='pt',add_special_tokens=False).input_ids.to(model.get_device())
    audio=model.encode_audio(audio_values)
    embeddings,_=model.insert_audio_embeds(audio,model.text_embeddings(ids),ids,None,model.audio_token_id)
    out=model.llm.generate(inputs_embeds=embeddings,attention_mask=torch.ones(embeddings.shape[:2],device=embeddings.device,dtype=torch.long),max_new_tokens=max_new_tokens,do_sample=False,**kwargs)
    return model.tokenizer.decode(out[0],skip_special_tokens=True)

@torch.inference_mode()
def answer_scores(model,audio_values):
    # Dataset audio contains the question and choices; no text transcript leaks.
    prompt=create_prompt(model.tokenizer,AUDIO_TOKEN+'Listen to the multiple-choice question and its options. Choose the correct option.',None)+'Answer:'
    ids=model.tokenizer(prompt,return_tensors='pt',add_special_tokens=False).input_ids.to(model.get_device())
    audio=model.encode_audio(audio_values)
    embeds,_=model.insert_audio_embeds(audio,model.text_embeddings(ids),ids,None,model.audio_token_id)
    logits=model.llm(inputs_embeds=embeds,attention_mask=torch.ones(embeds.shape[:2],device=embeds.device,dtype=torch.long),use_cache=False).logits[0,-1].float()
    candidates=[model.tokenizer.encode(' '+letter,add_special_tokens=False) for letter in 'ABCD']
    # Score full candidate strings when the tokenizer splits leading space.
    if all(len(x)==1 for x in candidates):
        return logits.log_softmax(-1)[[x[0] for x in candidates]].cpu().tolist()
    scores=[]
    for candidate in candidates:
        target=torch.tensor([candidate],device=embeds.device)
        extended=torch.cat([embeds,model.llm.get_input_embeddings()(target)],1)
        lp=model.llm(inputs_embeds=extended,use_cache=False).logits.float().log_softmax(-1)
        pos=torch.arange(len(candidate),device=embeds.device)+embeds.size(1)-1
        scores.append(float(lp[0,pos,target[0]].sum()))
    return scores
