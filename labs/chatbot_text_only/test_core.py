import unittest
from core import Session
MODEL="gpt-5.6-luna"
class TestCore(unittest.TestCase):
    def setUp(self):
        self.calls=[]
        self.submit=lambda **kw: (self.calls.append(kw) or "respuesta")
    def session(self,**kw):
        return Session(self.submit,enabled=True,model=MODEL,**kw)
    def test_off_default(self):
        self.assertEqual(Session(self.submit).ask("hola")[0],"OFF")
        self.assertEqual(self.calls,[])
    def test_model_mismatch(self):
        self.assertEqual(Session(self.submit,enabled=True,model="otro").ask("hola")[0],"OFF")
        self.assertEqual(self.calls,[])
    def test_text_success(self):
        s=self.session();self.assertEqual(s.ask("  hola  "),("OK","respuesta"))
        self.assertEqual(s.messages,[{"role":"user","content":"hola"},{"role":"assistant","content":"respuesta"}])
        self.assertEqual(self.calls[0]["model"],MODEL);self.assertFalse(self.calls[0]["store"]);self.assertEqual(self.calls[0]["max_output_tokens"],512)
        self.assertIn("You have no tools",self.calls[0]["instructions"])
    def test_empty_and_invalid(self):
        s=self.session()
        for p in (" ",None,123,"x"*4001):
            self.assertEqual(s.ask(p)[0],"INVALID")
        self.assertEqual(self.calls,[])
    def test_bound_history(self):
        s=self.session()
        for i in range(15):s.ask(f"hola {i}")
        self.assertEqual(len(s.messages),20)
        self.assertTrue(all(len(c["input"])<=20 for c in self.calls))
    def test_private_sessions(self):
        a=self.session();b=self.session();a.ask("uno");b.ask("dos")
        self.assertEqual(self.calls[-1]["input"],[{"role":"user","content":"dos"}])
    def test_provider_error(self):
        def fail(**kw): raise RuntimeError("sensitive detail not for display")
        s=Session(fail,enabled=True,model=MODEL);status,answer=s.ask("hola")
        self.assertEqual(status,"ERROR")
        self.assertNotIn("sensitive",answer)
        self.assertEqual(s.messages[-1]["role"],"assistant")
    def test_empty_provider_answer(self):
        s=Session(lambda **kw:"   ",enabled=True,model=MODEL)
        self.assertEqual(s.ask("hola")[0],"EMPTY")
if __name__=="__main__":unittest.main()
