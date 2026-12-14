import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
LABELS=['urgency','authority','secrecy','sensitive_request','threat']
# Abstract German annotations, not operational scam scripts.
EXAMPLES=[
(['Unangemessener Zeitdruck','Keine Bedenkzeit','Überstürzte Entscheidung','Künstliche Dringlichkeit','Sofortiger Handlungsdruck','Entscheidung ohne Prüfung'],0),
(['Ungeprüfte Autoritätsbehauptung','Anmaßung einer Amtsstellung','Vorgegebene Weisungsbefugnis','Missbrauch einer Hierarchie','Unbestätigte Identität einer Führungskraft','Behauptete institutionelle Macht'],1),
(['Erzwungene Geheimhaltung','Unterbindung von Rückfragen','Verbot externer Beratung','Isolation von Vertrauenspersonen','Druck zur Verschwiegenheit','Verhinderung unabhängiger Rücksprache'],2),
(['Ungewöhnliche Anfrage nach Zugangsdaten','Abfrage vertraulicher Informationen','Anforderung geheimer Kennzahlen','Bitte um sensible Kontodaten','Nachfrage nach einem Passwort','Anforderung privater Sicherheitscodes'],3),
(['Einschüchterung durch Konsequenzen','Androhung eines Nachteils','Drohung mit Sanktionen','Psychischer Zwang','Angst vor Bestrafung','Druck durch angedrohten Verlust'],4)]
BENIGN=['Termin für nächste Woche vereinbaren','Unabhängige Prüfung ist willkommen','Bitte keine Passwörter weitergeben','Die Identität kann überprüft werden','Eine Rücksprache ist möglich','Zeit für eine Entscheidung nehmen']
def dataset():
    rows=[]
    for group in range(6):
        for phrases,i in EXAMPLES:
            y=[0]*5; y[i]=1
            rows.append((phrases[group],y,group))
        rows.append((BENIGN[group],[0]*5,group))
    return rows

def train(rows):
    return make_pipeline(TfidfVectorizer(analyzer='char',ngram_range=(2,5),sublinear_tf=True),OneVsRestClassifier(LogisticRegression(C=5,class_weight='balanced',random_state=42))).fit([r[0] for r in rows],np.array([r[1] for r in rows]))

def assess(model,text,threshold=.5):
    if not text.strip(): return {'status':'insufficient_input','scores':{}}
    p=model.predict_proba([text])[0]
    return {'status':'review' if max(p)>=threshold else 'no_indicator_detected','scores':dict(zip(LABELS,map(float,p)))}
