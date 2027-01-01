import os, re, unicodedata, numpy as np
from kokoro_onnx import Kokoro
from scipy.signal import resample_poly
M=os.environ.get("MODELS",os.path.expanduser("~/models"))
K=Kokoro(M+"/kokoro.onnx",M+"/voices.bin")
ACC={'á':('a',1,0),'é':('e',1,0),'í':('i',1,0),'ó':('o',1,0),'ú':('u',1,0),
     'â':('a',1,1),'ê':('e',1,1),'î':('i',1,1),'ô':('o',1,1),'û':('u',1,1),
     'à':('a',0,1),'è':('e',0,1),'ì':('i',0,1),'ò':('o',0,1),'ù':('u',0,1)}
SPECIAL={'mga':'maŋˈa','ng':'naŋ'}
def word(w):
    w=w.lower()
    if w in SPECIAL: return SPECIAL[w]
    chars=[];stress=None;glot=False
    for c in w:
        if c in ACC:
            b,s,g=ACC[c]
            if s: stress=len(chars)
            glot=glot or g
            chars.append(b)
        elif c.isalpha(): chars.append(c)
    s=''.join(chars)
    V='aeiou'
    vpos=[i for i,c in enumerate(s) if c in V]
    if stress is None and len(vpos)>1: stress=vpos[-2]
    out='';i=0
    pass
    while i<len(s):
        two=s[i:i+2]
        if two=='ng': out+='ŋ';i+=2;continue
        if two=='ts': out+='tʃ';i+=2;continue
        if two=='dy': out+='dʒ';i+=2;continue
        if two=='sy': out+='ʃ';i+=2;continue
        c=s[i]
        if i==stress: out+='ˈ'
        out+={'e':'ɛ','g':'ɡ','r':'ɾ','y':'j','c':'k','j':'dʒ','f':'p','v':'b','q':'k','x':'ks','ñ':'nj','z':'s'}.get(c,c)
        i+=1
    pass
    return out
def g2p(t):
    t=unicodedata.normalize('NFC',t).replace('-', ' ').replace("'",'')
    toks=re.findall(r"[^\W\d_]+|\.\.\.|[.,!?…;:]",t)
    out=''
    for k in toks:
        if re.match(r"[^\W\d_]",k): out+=(' ' if out else '')+word(k)
        else: out+='…' if k=='...' else k
    return out
def trim(a,sr):
    e=np.abs(a)>0.012
    if not e.any(): return a
    i=np.argmax(e); j=len(a)-np.argmax(e[::-1])
    return a[max(0,i-int(.03*sr)):min(len(a),j+int(.12*sr))]
def say(text,voice,speed=1.0,shift=1.0):
    # shift>1 raises pitch and formants (child); <1 deepens
    a,sr=K.create(g2p(text),voice=voice,speed=speed/shift,is_phonemes=True,trim=False)
    if shift!=1.0:
        a=resample_poly(a,100,int(round(100*shift)))
    a=trim(np.asarray(a,dtype=np.float32),sr)
    a=a/(np.sqrt(np.mean(a[np.abs(a)>0.02]**2))+1e-9)*0.11
    return np.clip(a,-0.97,0.97).astype(np.float32),sr
