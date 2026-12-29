"""Private OFF-only text-session experiment. No provider or credential loader."""
from instructions import SYSTEM_INSTRUCTIONS

MODEL="gpt-5.6-luna"
MAX_INPUT_CHARS=4000
MAX_HISTORY_MESSAGES=20
MAX_OUTPUT_TOKENS=512
ERROR="El servicio de IA no está disponible temporalmente. No se realizó ninguna acción externa."
EMPTY="No pude generar una respuesta útil. Inténtalo nuevamente o solicita seguimiento humano."

class Session:
    def __init__(self, submit, *, enabled=False, model=None):
        self._submit=submit
        self._enabled=enabled is True and model==MODEL
        self.messages=[]
    def _append(self, role, content):
        self.messages.append({"role":role,"content":content})
        self.messages=self.messages[-MAX_HISTORY_MESSAGES:]
    def ask(self, prompt):
        if not self._enabled:
            return ("OFF","")
        if not isinstance(prompt,str):
            return ("INVALID","")
        prompt=prompt.strip()
        if not prompt or len(prompt)>MAX_INPUT_CHARS:
            return ("INVALID","")
        self._append("user",prompt)
        try:
            answer=self._submit(model=MODEL,instructions=SYSTEM_INSTRUCTIONS,
                input=[dict(m) for m in self.messages],
                max_output_tokens=MAX_OUTPUT_TOKENS,store=False)
            answer=answer.strip() if isinstance(answer,str) else ""
            status="OK" if answer else "EMPTY"
            if not answer:answer=EMPTY
        except Exception:
            status,answer="ERROR",ERROR
        self._append("assistant",answer)
        return (status,answer)
