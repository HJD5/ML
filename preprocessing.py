"""Лексическая нормализация без сетевых запросов во время работы приложения."""
from functools import lru_cache
import re
import pymorphy3

BASE_STOP_WORDS = 'и в во на по с со к ко из от до для за о об при над под между или а но это как что который которая которые также более этой этого этих был была были быть исследование исследования работа работы статья статьи метод метода методы результатов результаты помощью основе представляет рассматривается предложен показано использование позволяет'.split()
STOP_WORDS = set(BASE_STOP_WORDS) | set('который этот весь свой наш такой тот один другой являться мочь позволять рассматривать проводить получать представлять исследовать использовать результат исследование работа статья метод данные задача цель вывод показывать автор поэтому например однако the and of in to a for is on with by an are as at from this that be or was were using study results methods және мен пен бен үшін бұл осы ол оның бойынша ретінде арқылы туралы бар болып табылады зерттеу мақала әдіс нәтиже'.split())
STOP_WORDS.update('ve veya ile için bir bu şu da de olarak olan göre gibi daha çok çalışma araştırma makale yöntem sonuç sonuçlar'.split())

@lru_cache(maxsize=1)
def morphology():
    return pymorphy3.MorphAnalyzer()

@lru_cache(maxsize=100000)
def lemma(word):
    if re.fullmatch('[а-яё]+', word):
        parses = morphology().parse(word)
        if parses[0].is_known:
            return parses[0].normal_form
    return word

def tokenize(text):
    # Unicode lower() turns Turkish capital İ into i + combining dot, splitting words.
    lowered = text.replace('İ', 'I').lower()
    return [normal for word in re.findall(r'[^\W\d_]{3,}', lowered)
            if (normal := lemma(word)) not in STOP_WORDS]
