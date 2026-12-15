"""Local multilingual encoder with overlapping token windows, no remote inference."""
from functools import lru_cache
import importlib.util
from threading import RLock
import numpy as np
from sklearn.preprocessing import normalize
from download_model import MODEL_DIR

ENCODER_LOCK=RLock()

def available():
    return (MODEL_DIR/'model.safetensors').exists() and (MODEL_DIR/'provenance.json').exists() and importlib.util.find_spec('sentence_transformers') is not None

@lru_cache(maxsize=1)
def encoder():
    if not available():
        raise ValueError('Семантикалық модель орнатылмаған. install_semantic.bat файлын іске қосыңыз.')
    try:
        from sentence_transformers import SentenceTransformer
        import torch
        torch.set_num_threads(min(4,torch.get_num_threads()))
        return SentenceTransformer(str(MODEL_DIR),device='cpu',local_files_only=True,trust_remote_code=False)
    except ImportError as exc:
        raise ValueError('Семантикалық модель үшін install_semantic.bat файлын іске қосыңыз.') from exc

def encode_documents(texts):
    with ENCODER_LOCK:
        model=encoder()
        tokenizer=model.tokenizer
        # Model limit is 128 tokens: every document is covered by overlapping 96-token windows.
        windows=[]; owners=[]
        for index,text in enumerate(texts):
            ids=tokenizer.encode(text,add_special_tokens=False,verbose=False)
            for start in range(0,max(1,len(ids)),80):
                segment=ids[start:start+96]
                windows.append(tokenizer.decode(segment,skip_special_tokens=True))
                owners.append(index)
                if start+96>=len(ids):
                    break
        vectors=model.encode(windows,batch_size=24,normalize_embeddings=True,show_progress_bar=False,convert_to_numpy=True)
        pooled=np.zeros((len(texts),vectors.shape[1]),dtype=np.float32)
        counts=np.zeros(len(texts),dtype=np.int32)
        for owner,vector in zip(owners,vectors):
            pooled[owner]+=vector;counts[owner]+=1
        pooled/=counts[:,None]
        return normalize(pooled)
