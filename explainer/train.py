"""Trains the page's tiny GPT on a CPU: python train.py -> model.json, model.js, parity.json"""
import random,json,base64,time,collections,re,sys
import numpy as np, jax, jax.numpy as jnp
from corpus import story
VOCAB,T,D,H,L=360,64,64,4,2; STEPS=int(sys.argv[1]) if len(sys.argv)>1 else 8000
chars=list("\n abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,?!'")
def words(t): return re.findall(r" ?[A-Za-z']+| ?[^A-Za-z' \n]|\n| ",t)
r=random.Random(1); cnt=collections.Counter(w for _ in range(4000) for w in words(story(r,False)))
seqs={w:tuple(w) for w in cnt}; merges=[]
while len(chars)+len(merges)<VOCAB:
    p=collections.Counter()
    for w,s in seqs.items():
        for x in zip(s,s[1:]): p[x]+=cnt[w]
    if not p: break
    (a,b),_=max(p.items(),key=lambda x:(x[1],x[0])); merges.append([a,b])
    for w,s in seqs.items():
        o=[];i=0
        while i<len(s):
            if s[i:i+2]==(a,b): o.append(a+b);i+=2
            else: o.append(s[i]);i+=1
        seqs[w]=tuple(o)
vocab=chars+[a+b for a,b in merges]; V=len(vocab); ix={v:i for i,v in enumerate(vocab)}
rank={(a,b):i for i,(a,b) in enumerate(merges)}; cache={}
def enc(t):
    out=[]
    for w in words(t):
        if w not in cache:
            s=list(w)
            while True:
                c=[(rank.get(x,1e9),i) for i,x in enumerate(zip(s,s[1:]))]
                if not c or min(c)[0]==1e9: break
                m=merges[min(c)[0]]; o=[];i=0
                while i<len(s):
                    if s[i:i+2]==m: o.append(m[0]+m[1]);i+=2
                    else: o.append(s[i]);i+=1
                s=o
            cache[w]=[ix[x] for x in s]
        out+=cache[w]
    return out
print("vocab",V,"whole words",sum(len(s)==1 for s in seqs.values()),"/",len(seqs))
def data(n,seed):
    r=random.Random(seed); X=np.zeros((n,T+1),np.int32)
    for i in range(n):
        s=[]
        while len(s)<T+1: s+=enc(story(r))
        X[i]=s[:T+1]
    return X
rng=np.random.default_rng(0); N=lambda *s,sd=.02: jnp.array(rng.normal(0,sd,s),jnp.float32)
P={"wte":N(V,D),"wpe":N(T,D),"lnf_g":jnp.ones(D),"lnf_b":jnp.zeros(D)}
for l in range(L):
    for k,s in dict(q=(D,D),k=(D,D),v=(D,D),o=(D,D),up=(D,4*D),dn=(4*D,D)).items(): P[f"{l}.{k}"]=N(*s)
    P[f"{l}.upb"]=jnp.zeros(4*D);P[f"{l}.dnb"]=jnp.zeros(D)
    for n in("ln1","ln2"): P[f"{l}.{n}_g"]=jnp.ones(D);P[f"{l}.{n}_b"]=jnp.zeros(D)
def ln(x,g,b): return (x-x.mean(-1,keepdims=True))/jnp.sqrt(x.var(-1,keepdims=True)+1e-5)*g+b
def fwd(P,x):
    B,n=x.shape; h=P["wte"][x]+P["wpe"][:n]; mask=jnp.tril(jnp.ones((n,n),bool))
    for l in range(L):
        z=ln(h,P[f"{l}.ln1_g"],P[f"{l}.ln1_b"]); f=lambda k:(z@P[f"{l}.{k}"]).reshape(B,n,H,D//H).transpose(0,2,1,3)
        a=f("q")@f("k").swapaxes(-1,-2)/np.sqrt(D//H); a=jax.nn.softmax(jnp.where(mask,a,-1e9),-1)
        h=h+(a@f("v")).transpose(0,2,1,3).reshape(B,n,D)@P[f"{l}.o"]
        z=ln(h,P[f"{l}.ln2_g"],P[f"{l}.ln2_b"]); h=h+jax.nn.gelu(z@P[f"{l}.up"]+P[f"{l}.upb"])@P[f"{l}.dn"]+P[f"{l}.dnb"]
    return ln(h,P["lnf_g"],P["lnf_b"])@P["wte"].T
def loss(P,x): lp=jax.nn.log_softmax(fwd(P,x[:,:-1])); return -jnp.take_along_axis(lp,x[:,1:,None],-1).mean()
@jax.jit
def step(P,m,v,x,t):
    l,g=jax.value_and_grad(loss)(P,x); lr=3e-3*jnp.minimum(t/200,1)*(.02+.98*.5*(1+jnp.cos(jnp.pi*t/STEPS)))
    m=jax.tree.map(lambda a,b:.9*a+.1*b,m,g); v=jax.tree.map(lambda a,b:.99*a+.01*b*b,v,g)
    P=jax.tree.map(lambda p,a,b:p-lr*(a/(1-.9**t)/(jnp.sqrt(b/(1-.99**t))+1e-8)+.01*p),P,m,v); return P,m,v,l
X=data(60000,2); val=data(500,3); m=v=jax.tree.map(jnp.zeros_like,P); t0=time.time(); hist=[]
for t in range(1,STEPS+1):
    P,m,v,l=step(P,m,v,X[rng.integers(0,len(X),64)],float(t))
    if t in(1,100) or t%500==0: hist.append([t,float(loss(P,val))]); print(t,hist[-1][1],round(time.time()-t0),flush=True)
def pack(a):
    a=np.array(a); s=float(abs(a).max()/32767); return dict(shape=a.shape,scale=s,data=base64.b64encode(np.round(a/s).astype("<i2").tobytes()).decode())
json.dump(dict(cfg=dict(T=T,D=D,H=H,L=L),params=sum(a.size for a in P.values()),hist=hist,chars=chars,merges=merges,w={k:pack(a) for k,a in P.items()}),open("model.json","w"))
open("model.js","w").write("var MODEL = "+open("model.json").read()+";\n")  # the pages load this one, so they also open without a server
ref=[]
for s in ["Lily has a red ball. Tom has a blue kite. The ball is","Lily has a red ball. Tom has a blue kite. Tom likes the","Tom has a little pink cat. The cat is hungry.","Mia has a little black dog. The dog is sad.","Kideok has a green hat. Mia has a pink cup. The hat is","One day, Anna went to the park. She found a yellow boat in the"]:
    i=enc(s); p=jax.nn.softmax(fwd(P,jnp.array([i]))[0,-1]); o=np.argsort(-p)[:6]
    print(s,[vocab[x] for x in i][:6],[(vocab[j],round(float(p[j]),3)) for j in o]); ref.append(dict(text=s,ids=i,p=[float(x) for x in p]))
json.dump(ref,open("parity.json","w"))
