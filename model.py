"""Четыре варианта кластеризации. Метки не входят в признаки."""
from dataclasses import dataclass
import re
import unicodedata
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from preprocessing import BASE_STOP_WORDS as STOP_WORDS, tokenize

METHODS = {'semantic': 'Көптілді семантикалық модель', 'lemma_lsa': 'Лемматизация + TF-IDF + LSA',
           'baseline': 'TF-IDF (бастапқы модель)', 'char_lsa': 'Таңбалық TF-IDF + LSA'}

def prepare(frame):
    if not {'title', 'abstract'}.issubset(frame.columns):
        raise ValueError('CSV файлында title және abstract бағандары болуы керек.')
    data = frame.copy()
    if frame.columns.duplicated().any():
        raise ValueError('CSV файлында қайталанатын баған атаулары бар.')
    for col in ['title', 'abstract']:
        data[col] = data[col].fillna('').astype(str).str.strip()
        if data[col].str.len().gt(30000).any():
            raise ValueError('Бір мәтін 30 000 таңбадан аспауы керек.')
    data = data.loc[data['title'].ne('') & data['abstract'].ne('')]
    keys=data[['title','abstract']].map(lambda text: re.sub(r'\s+',' ',unicodedata.normalize('NFC',text)).casefold())
    data = data.loc[~keys.duplicated()].reset_index(drop=True)
    if (data.title.str.len()+data.abstract.str.len()).sum()>5_000_000:
        raise ValueError('Мәтіндердің жалпы көлемі 5 миллион таңбадан аспауы керек.')
    if not 4 <= len(data) <= 2000:
        raise ValueError('Бос және қайталанатын жолдарды жойғаннан кейін 4–2000 мақала қалуы керек.')
    return data

class TextFeatures:
    def __init__(self, method):
        self.method = method
        self.svd = None

    def fit_transform(self, texts):
        if self.method == 'baseline':
            self.vectorizer = TfidfVectorizer(stop_words=STOP_WORDS, ngram_range=(1, 2), max_features=15000, sublinear_tf=True)
        else:
            common = dict(min_df=2 if len(texts) >= 10 else 1, max_df=.8 if len(texts) >= 10 else 1.0, sublinear_tf=True)
            if self.method in ('lemma_lsa','semantic'):
                self.vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, max_features=15000, **common)
            else:
                self.vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), max_features=30000, **common)
        try:
            self.lexical = self.vectorizer.fit_transform(texts)
        except ValueError:
            if self.method == 'baseline':
                raise
            self.vectorizer.set_params(min_df=1, max_df=1.0)
            self.lexical = self.vectorizer.fit_transform(texts)
        if self.method=='semantic':
            from semantic import encode_documents
            self.matrix=encode_documents(texts)
            return self.matrix
        if np.any(self.lexical.getnnz(axis=1) == 0) and self.method!='baseline':
            self.vectorizer.set_params(min_df=1,max_df=1.0)
            self.lexical=self.vectorizer.fit_transform(texts)
        if np.any(self.lexical.getnnz(axis=1) == 0):
            raise ValueError('Кейбір мәтіндерде сөздіктегі сөздер жоқ. Аңдатпаларды толықтырыңыз немесе бастапқы модельді таңдаңыз.')
        if self.method != 'baseline' and min(self.lexical.shape) >= 4:
            self.svd = TruncatedSVD(n_components=min(50,self.lexical.shape[0]-1,self.lexical.shape[1]-1), random_state=42)
            self.matrix = normalize(self.svd.fit_transform(self.lexical))
        else:
            self.matrix = self.lexical
        return self.matrix

    def transform(self, texts):
        if self.method=='semantic':
            from semantic import encode_documents
            return encode_documents(texts)
        vectors = self.vectorizer.transform(texts)
        return normalize(self.svd.transform(vectors)) if self.svd is not None else vectors

@dataclass
class Result:
    data: pd.DataFrame
    groups: pd.DataFrame
    scores: pd.DataFrame
    points: pd.DataFrame
    features: TextFeatures
    estimator: object
    metrics: dict

    @property
    def vectorizer(self):
        return self.features.vectorizer

    def encode(self, title, abstract):
        text = f'{title} {abstract}'.strip()
        if not text:
            raise ValueError('Мақала атауын немесе аңдатпасын енгізіңіз.')
        vector = self.features.transform([text])
        norm = float(vector.multiply(vector).sum()) if hasattr(vector,'multiply') else float(np.sum(vector**2))
        if norm < 1e-12:
            raise ValueError('Мәтінде оқыту сөздігіндегі сөздер жоқ. Тақырыбы жақын мақаланы енгізіңіз.')
        return vector

    def assign(self, title, abstract):
        vector = self.encode(title, abstract)
        cluster = int(self.estimator.predict(vector)[0])
        similarity = float(cosine_similarity(vector,self.estimator.cluster_centers_[cluster:cluster+1])[0,0])
        group = self.groups.loc[self.groups.cluster.eq(cluster+1)].iloc[0]
        return cluster+1, group['keywords'], similarity

    def neighbors(self, title, abstract, count=3):
        similarities = cosine_similarity(self.encode(title,abstract),self.features.matrix).ravel()
        indices = similarities.argsort()[::-1][:count]
        columns = [c for c in ['title','cluster','source'] if c in self.data]
        table = self.data.iloc[indices][columns].copy()
        table['similarity'] = similarities[indices]
        return table.reset_index(drop=True)

    def inspect(self, title, abstract):
        vector=self.encode(title,abstract)
        assigned=int(self.estimator.predict(vector)[0])
        similarities=cosine_similarity(vector,self.estimator.cluster_centers_).ravel()
        ranked=similarities.argsort()[::-1]
        alternative=next(int(i) for i in ranked if i!=assigned)
        similarity=float(similarities[assigned])
        margin=similarity-float(similarities[alternative])
        threshold=self.metrics['support_thresholds'][str(assigned+1)]
        weak=similarity<threshold or margin<.03
        nearest=cosine_similarity(vector,self.features.matrix).ravel()
        indices=nearest.argsort()[::-1][:5]
        neighbors=self.data.iloc[indices][[c for c in ['title','abstract','cluster','source'] if c in self.data]].copy()
        neighbors['similarity']=nearest[indices]
        return dict(cluster=assigned+1,similarity=similarity,margin=margin,threshold=threshold,
                    needs_review=bool(weak),alternatives=[dict(cluster=int(i)+1,similarity=float(similarities[i])) for i in ranked[:3]],
                    neighbors=neighbors)

def fit(frame, k=None, method='lemma_lsa'):
    if method not in METHODS:
        raise ValueError('Белгісіз модель түрі.')
    data = prepare(frame)
    if k is not None and (not isinstance(k,(int,np.integer)) or not 2 <= k < len(data)):
        raise ValueError('Топ саны кемінде 2 және мақала санынан аз болуы керек.')
    features = TextFeatures(method)
    try:
        matrix = features.fit_transform((data.title+' '+data.abstract).tolist())
    except ValueError as exc:
        raise ValueError('Мәтіндерден белгілер алу мүмкін болмады. Аңдатпаларды тексеріңіз немесе басқа модельді таңдаңыз.') from exc
    candidates = [k] if k is not None else range(2,min(8,len(data)-1)+1)
    rows, best = [], None
    for count in candidates:
        estimator = KMeans(n_clusters=count,n_init=20,random_state=42)
        labels = estimator.fit_predict(matrix)
        if len(np.unique(labels)) != count:
            continue
        score = float(silhouette_score(matrix,labels,metric='cosine', sample_size=min(1000,len(data)),random_state=42))
        sizes = np.bincount(labels)
        rows.append(dict(k=count,silhouette_cosine=score,smallest_group=int(sizes.min()),largest_group=int(sizes.max())))
        if best is None or score > best[0]:
            best = score,estimator,labels
    if best is None:
        raise ValueError('Мәтіндер тым ұқсас: көрсетілген топ санын бөліп алу мүмкін емес.')
    score,estimator,labels = best
    data['cluster'] = labels+1
    # Ключевые слова берём из TF-IDF, а не из координат LSA.
    if method == 'char_lsa':
        words = TfidfVectorizer(tokenizer=tokenize,token_pattern=None,max_features=15000)
        try:
            keyword_matrix = words.fit_transform((data.title+' '+data.abstract).tolist())
        except ValueError:
            words = TfidfVectorizer(analyzer='char_wb',ngram_range=(3,4),max_features=5000)
            keyword_matrix = words.fit_transform((data.title+' '+data.abstract).tolist())
        terms = words.get_feature_names_out()
    else:
        keyword_matrix = features.lexical
        terms = features.vectorizer.get_feature_names_out()
    groups=[]
    for cluster in range(estimator.n_clusters):
        indices=np.flatnonzero(labels==cluster)
        weights=np.asarray(keyword_matrix[indices].mean(axis=0)).ravel()
        outside=labels!=cluster
        if np.any(outside):
            weights=weights-np.asarray(keyword_matrix[outside].mean(axis=0)).ravel()
        top=[terms[i] for i in weights.argsort()[::-1] if weights[i]>0][:8]
        similarities=cosine_similarity(matrix[indices],estimator.cluster_centers_[cluster:cluster+1]).ravel()
        representative=data.iloc[indices[int(similarities.argmax())]]['title']
        groups.append(dict(cluster=cluster+1,count=len(indices),keywords=', '.join(top),representative=representative))
    data['keywords']=data.cluster.map({g['cluster']:g['keywords'] for g in groups})
    if matrix.shape[1]>=3:
        xy=TruncatedSVD(n_components=2,random_state=42).fit_transform(matrix)
    else:
        dense=matrix.toarray() if hasattr(matrix,'toarray') else matrix
        xy=np.column_stack((dense[:,0],np.zeros(len(data))))
    points=pd.DataFrame(dict(x=xy[:,0],y=xy[:,1],cluster=data.cluster.astype(str),title=data.title))
    similarities=cosine_similarity(matrix,estimator.cluster_centers_)
    own=similarities[np.arange(len(data)),labels]
    thresholds={str(cluster+1):float(np.quantile(own[labels==cluster],.10)) for cluster in range(estimator.n_clusters)}
    data['centroid_similarity']=own
    margins=own-np.max(np.where(np.arange(estimator.n_clusters)[None,:]==labels[:,None],-np.inf,similarities),axis=1)
    data['margin']=margins
    data['needs_review']=[bool(own[i]<thresholds[str(labels[i]+1)] or margins[i]<.03) for i in range(len(data))]
    stability=[]
    for seed in [7,21,84]:
        other=KMeans(n_clusters=estimator.n_clusters,n_init=10,random_state=seed).fit_predict(matrix)
        stability.append(adjusted_rand_score(labels,other))
    metrics=dict(articles=len(data),removed_rows=len(frame)-len(data),clusters=estimator.n_clusters,
                 features=features.lexical.shape[1],dimensions=matrix.shape[1],method=method,silhouette_cosine=score)
    metrics.update(stability_ari=float(np.mean(stability)),stability_min=float(min(stability)),
                   support_thresholds=thresholds,review_articles=int(data.needs_review.sum()),random_state=42,
                   silhouette_sample_size=min(1000,len(data)),version='3.0')
    if 'reference_topic' in data and data.reference_topic.notna().all() and data.reference_topic.nunique()>1:
        metrics['adjusted_rand_index']=float(adjusted_rand_score(data.reference_topic.astype(str),labels))
    return Result(data,pd.DataFrame(groups),pd.DataFrame(rows),points,features,estimator,metrics)
