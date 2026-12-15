import unittest
from semantic import available,encode_documents

@unittest.skipUnless(available(),'Optional semantic model not installed')
class SemanticTests(unittest.TestCase):
    def test_multilingual_similarity_smoke(self):
        # A smoke check of four languages, not a scientific-corpus quality evaluation.
        texts=['Солнечная энергия используется для производства электричества.',
               'Solar energy is used to generate electricity.',
               'Күн энергиясы электр қуатын өндіру үшін қолданылады.',
               'Güneş enerjisi elektrik üretmek için kullanılır.',
               'Древняя история и археология городов.']
        vectors=encode_documents(texts)
        similarity=vectors@vectors.T
        self.assertEqual(vectors.shape,(5,384))
        for i in range(4):
            for j in range(4):
                if i != j:
                    self.assertGreater(similarity[i,j],similarity[i,4])
        self.assertAlmostEqual(float(similarity[0,0]),1,places=5)

    def test_four_language_grouping_smoke(self):
        import json
        from pathlib import Path
        import pandas as pd
        from model import fit
        rows=json.loads((Path(__file__).parent/'data'/'demo_four_languages.json').read_text(encoding='utf-8'))
        result=fit(pd.DataFrame(rows),k=2,method='semantic')
        self.assertEqual(len(result.data),8)
        self.assertEqual(result.data.groupby('reference_topic').cluster.nunique().tolist(),[1,1])
        self.assertEqual(result.data.cluster.nunique(),2)
        for row in rows:
            prediction=result.inspect(row['title'],row['abstract'])
            expected=int(result.data.loc[result.data.title.eq(row['title']),'cluster'].iloc[0])
            self.assertEqual(prediction['cluster'],expected)

    def test_long_documents_are_finite(self):
        import numpy as np
        text=('Солнечные панели производят электричество. '*120)
        vector=encode_documents([text])
        self.assertTrue(np.isfinite(vector).all())
        self.assertAlmostEqual(float(np.linalg.norm(vector)),1,places=5)

if __name__=='__main__':
    unittest.main()
