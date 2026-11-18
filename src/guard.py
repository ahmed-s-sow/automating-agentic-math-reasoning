"""Garde-fou contre les comparaisons de réponses qui ne s'arrêtent jamais.

Le comparateur v2 (figé) a sa propre limite de 4 s (SIGALRM). Mais certaines fonctions de sympy attrapent
toutes les exceptions : l'interruption est alors avalée et le calcul continue sans fin (blocage observé sur
les parts 5 et 8 : evalf d'une somme infinie, euler_maclaurin). Ce garde-fou utilise un AUTRE minuteur
(temps CPU, SIGVTALRM), qui ne gêne pas celui du comparateur, et une exception qui ne dérive pas de
Exception : sympy ne peut donc pas l'avaler. Il ne se déclenche qu'après 30 s de calcul sur UNE comparaison,
c'est-à-dire seulement là où le calcul aurait bloqué ; la comparaison est alors comptée « différente »."""
import signal
HITS = []
class _Hang(BaseException):
    pass
def _handler(signum, frame):
    raise _Hang()
def guarded(f, *args, limit=30.0, default=None):
    old = signal.signal(signal.SIGVTALRM, _handler)
    signal.setitimer(signal.ITIMER_VIRTUAL, limit, 1.0)      # puis toutes les 1 s, tant que le calcul n'est pas sorti
    try:
        return f(*args)
    except _Hang:
        HITS.append(tuple(str(a)[:120] for a in args)); return default
    finally:
        while True:
            try:
                signal.setitimer(signal.ITIMER_VIRTUAL, 0, 0); break
            except _Hang:
                continue
        signal.signal(signal.SIGVTALRM, old)
