"""One-time download; all publication inference stays on this computer."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import hashlib
import urllib.request

MODEL_ID = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
REVISION = 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
MODEL_DIR = Path(__file__).parent/'models'/'multilingual-minilm'
FILES = ['config.json','config_sentence_transformers.json','model.safetensors','modules.json',
         'sentence_bert_config.json','special_tokens_map.json','tokenizer.json','tokenizer_config.json',
         'sentencepiece.bpe.model','1_Pooling/config.json','README.md']
WEIGHT_SHA256='eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b'

def download():
    MODEL_DIR.mkdir(parents=True,exist_ok=True)
    def fetch(name):
        path=MODEL_DIR/name
        if path.exists() and path.stat().st_size>0:
            return
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(path.suffix+'.partial')
        with urllib.request.urlopen(f'https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}',timeout=120) as response, tmp.open('wb') as stream:
            while chunk:=response.read(1024*1024):
                stream.write(chunk)
        tmp.replace(path)
        print(name, path.stat().st_size, flush=True)
    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(fetch,FILES))
    digest=hashlib.sha256()
    with (MODEL_DIR/'model.safetensors').open('rb') as stream:
        while chunk:=stream.read(1024*1024):digest.update(chunk)
    if digest.hexdigest()!=WEIGHT_SHA256:
        raise RuntimeError('Model checksum mismatch. Delete the local model.safetensors and retry.')
    (MODEL_DIR/'provenance.json').write_text(json.dumps(dict(model=MODEL_ID,revision=REVISION,license='Apache-2.0'),indent=2),encoding='utf-8')
    print('Model files ready.',flush=True)

if __name__=='__main__':
    download()
