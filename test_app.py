"""Проверка пользовательских сценариев через штатный Streamlit AppTest."""
from pathlib import Path
import unittest
import pandas as pd
from streamlit.testing.v1 import AppTest
from model import METHODS
from semantic import available

class AppTests(unittest.TestCase):
    def test_real_data_compare_search_and_new_article(self):
        root=Path(__file__).parent
        app=AppTest.from_file(str(root/'app.py'),default_timeout=60).run()
        self.assertFalse(app.exception)
        next(b for b in app.button if b.label=='Мақалаларды топтастыру').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value,'100')
        next(b for b in app.button if b.label=='Модельдерді салыстыру').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state['comparison'][1]),len(METHODS) if available() else len(METHODS)-1)
        row=pd.read_csv(root/'data'/'real_100_ru.csv').iloc[0]
        next(i for i in app.text_input if i.label=='Мақала атауы').set_value(row.title)
        app.text_area[0].set_value(row.abstract)
        next(b for b in app.button if b.label=='Тобын анықтау').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.success),1)
        next(i for i in app.text_input if i.label=='Атауы немесе аңдатпасы бойынша іздеу').set_value('NONEXISTENTSEARCHTOKEN').run()
        self.assertFalse(app.exception)
        self.assertTrue(any('Көрсетілген мақалалар: 0' in c.value for c in app.caption))
        app.checkbox[0].uncheck().run()
        self.assertTrue(any('баптаулар өзгерді' in w.value for w in app.warning))
        next(b for b in app.button if b.label=='Мақалаларды топтастыру').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[1].value,'5')

if __name__=='__main__':
    unittest.main()
