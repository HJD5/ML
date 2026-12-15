from io import BytesIO
import unittest
import zipfile
import pandas as pd
from fastapi.testclient import TestClient
from server import app, parse_csv, safe_csv

class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client=TestClient(app)

    def test_complete_local_workflow(self):
        self.assertEqual(self.client.get('/api/health').status_code,200)
        response=self.client.post('/api/train',json={'dataset':'real','method':'lemma_lsa','k':5})
        self.assertEqual(response.status_code,200,response.text)
        result=response.json();token=result['run_id']
        self.assertEqual(len(result['articles']),100)
        row=result['articles'][0]
        predicted=self.client.post(f'/api/runs/{token}/predict',json={'title':row['title'],'abstract':row['abstract']})
        self.assertEqual(predicted.status_code,200,predicted.text)
        self.assertEqual(predicted.json()['cluster'],row['cluster'])
        self.assertAlmostEqual(predicted.json()['neighbors'][0]['similarity'],1,places=6)
        archive=self.client.get(f'/api/runs/{token}/export')
        self.assertEqual(archive.status_code,200)
        with zipfile.ZipFile(BytesIO(archive.content)) as zipped:
            self.assertIn('metrics.json',zipped.namelist())
            self.assertEqual(len(pd.read_csv(BytesIO(zipped.read('articles.csv')))),100)
        self.assertEqual(self.client.post('/api/runs/invalid/predict',json={}).status_code,404)

    def test_bad_inputs_and_csv(self):
        for text in ['', 'title,title,abstract\na,b,c', 'x,y\na,b']:
            response=self.client.post('/api/train',json={'csv_text':text,'method':'baseline'})
            self.assertEqual(response.status_code,422,response.text)
        self.assertEqual(self.client.post('/api/train',json={'method':'invalid'}).status_code,422)
        self.assertEqual(self.client.post('/api/train',json={'k':1}).status_code,422)
        frame=parse_csv('title;abstract\n"атау, бірге";"жол 1\nжол 2"\n')
        self.assertEqual(frame.iloc[0].abstract,'жол 1\nжол 2')
        protected=safe_csv(pd.DataFrame({'title':['=1+1','  @SUM(A1)','normal']})).decode('utf-8-sig')
        self.assertIn("'=1+1",protected)

    def test_cross_origin_mutation_rejected(self):
        response=self.client.post('/api/train',json={},headers={'Origin':'https://unrelated.example'})
        self.assertEqual(response.status_code,403)

if __name__=='__main__':
    unittest.main()
