"""Trains variants of the tiny GPT that differ in one design choice each.
python ablate.py run <part> <parts>  -> runs_<part>.json ;  python ablate.py merge -> runs.json"""
import json,re,random,sys,time,glob
import numpy as np, jax, jax.numpy as jnp
from corpus import story,COLORS,THINGS,GIRLS,BOYS
STEPS,B,T,SEEDS=1500,32,64,2
BASE=dict(act="gelu",norm="ln",res=True,L=2,D=64,H=4)
VAR=dict(base={},relu=dict(act="relu"),swiglu=dict(act="swiglu"),tanh=dict(act="tanh"),sigmoid=dict(act="sigmoid"),linear=dict(act="linear"),nomlp=dict(act="off"),
  nonorm=dict(norm="none"),rms=dict(norm="rms"),nores=dict(res=False),L1=dict(L=1),L4=dict(L=4),D16=dict(D=16),D32=dict(D=32),D128=dict(D=128),H1=dict(H=1),
  L6=dict(L=6),L6nores=dict(L=6,res=False),L6nonorm=dict(L=6,norm="none"))
if sys.argv[1]=="merge":
    o={}
    for f in sorted(glob.glob("runs_*.json")): o.update(json.load(open(f)))
    json.dump(dict(steps=STEPS,batch=B,seeds=SEEDS,runs={k:o[k] for k in VAR}),(w:=open("runs.json","w")),ensure_ascii=False,separators=(",",":")); w.close()
    open("runs.js","w").write("var RUNS = "+open("runs.json").read()+";\n"); sys.exit()
m=json.load(open("model.json")); vocab=m["chars"]+[a+b for a,b in m["merges"]]; V=len(vocab); ix={v:i for i,v in enumerate(vocab)}
rank={tuple(p):i for i,p in enumerate(m["merges"])}; cache={}
def enc(t):
    out=[]
    for w in re.findall(r" ?[A-Za-z']+| ?[^A-Za-z' \n]|\n| ",t):
        if w not in cache:
            s=list(w)
            while True:
                c=[(rank.get(p,10**9),i) for i,p in enumerate(zip(s,s[1:]))]
                if not c or min(c)[0]==10**9: break
                a,b=m["merges"][min(c)[0]]; o=[];i=0
                while i<len(s):
                    if s[i:i+2]==[a,b]: o.append(a+b);i+=2
                    else: o.append(s[i]);i+=1
                s=o
            cache[w]=[ix[x] for x in s]
        out+=cache[w]
    return out
def data(n,seed):
    r=random.Random(seed); X=np.zeros((n,T+1),np.int32)
    for i in range(n):
        s=[]
        while len(s)<T+1: s+=enc(story(r))
        X[i]=s[:T+1]
    return X
X,VAL=data(32000,2),jnp.array(data(300,3))
r=random.Random(9); Q=[]
while len(Q)<200:
    c=r.sample(COLORS,2);t=r.sample(THINGS,2);n=r.sample(GIRLS+BOYS,2);j=r.randrange(2)
    q=enc(f"{n[0]} has a {c[0]} {t[0]}. {n[1]} has a {c[1]} {t[1]}. {n[r.randrange(2)]} likes the {c[j]}"); Q.append((q,ix[" "+t[j]]))
assert len({len(q) for q,_ in Q})==1; QX=jnp.array([q for q,_ in Q]); QY=jnp.array([y for _,y in Q])
ACT=dict(gelu=jax.nn.gelu,relu=jax.nn.relu,silu=jax.nn.silu,tanh=jnp.tanh,sigmoid=jax.nn.sigmoid,linear=lambda x:x)
def make(cfg,seed):
    D,L=cfg["D"],cfg["L"]; g=np.random.default_rng(seed); N=lambda *s: jnp.array(g.normal(0,.05,s),jnp.float32); P=dict(wte=N(V,D),wpe=N(T,D))
    U=round(8*D/3) if cfg["act"]=="swiglu" else 4*D
    def nm(k):
        if cfg["norm"]!="none": P[k+"g"]=jnp.ones(D)
        if cfg["norm"]=="ln": P[k+"b"]=jnp.zeros(D)
    for l in range(L):
        for k in "qkvo": P[f"{l}{k}"]=N(D,D)
        nm(f"{l}n1")
        if cfg["act"]!="off":
            nm(f"{l}n2"); P[f"{l}up"]=N(D,U);P[f"{l}dn"]=N(U,D);P[f"{l}ub"]=jnp.zeros(U);P[f"{l}db"]=jnp.zeros(D)
            if cfg["act"]=="swiglu": P[f"{l}gt"]=N(D,U)
    nm("f"); return P
def forward(cfg):
    D,H,L=cfg["D"],cfg["H"],cfg["L"]
    def nrm(P,x,k):
        if cfg["norm"]=="none": return x
        if cfg["norm"]=="rms": return x/jnp.sqrt((x*x).mean(-1,keepdims=True)+1e-5)*P[k+"g"]
        return (x-x.mean(-1,keepdims=True))/jnp.sqrt(x.var(-1,keepdims=True)+1e-5)*P[k+"g"]+P[k+"b"]
    def f(P,x):
        b,n=x.shape; h=P["wte"][x]+P["wpe"][:n]; mask=jnp.tril(jnp.ones((n,n),bool)); keep=1. if cfg["res"] else 0.
        for l in range(L):
            z=nrm(P,h,f"{l}n1"); s=lambda k:(z@P[f"{l}{k}"]).reshape(b,n,H,D//H).transpose(0,2,1,3)
            a=jax.nn.softmax(jnp.where(mask,s("q")@s("k").swapaxes(-1,-2)/np.sqrt(D//H),-1e9),-1)
            h=keep*h+(a@s("v")).transpose(0,2,1,3).reshape(b,n,D)@P[f"{l}o"]
            if cfg["act"]!="off":
                z=nrm(P,h,f"{l}n2"); u=z@P[f"{l}up"]+P[f"{l}ub"]
                u=jax.nn.silu(z@P[f"{l}gt"])*u if cfg["act"]=="swiglu" else ACT[cfg["act"]](u)
                h=keep*h+u@P[f"{l}dn"]+P[f"{l}db"]
        return nrm(P,h,"f")@P["wte"].T
    return f
def train(cfg,seed):
    f=forward(cfg); P=make(cfg,seed); g=np.random.default_rng(100+seed); m=v=jax.tree.map(jnp.zeros_like,P)
    loss=lambda P,x: -jnp.take_along_axis(jax.nn.log_softmax(f(P,x[:,:-1])),x[:,1:,None],-1).mean()
    @jax.jit
    def step(P,m,v,x,t):
        d=jax.grad(loss)(P,x); lr=3e-3*jnp.minimum(t/100,1)*(.02+.98*.5*(1+jnp.cos(jnp.pi*t/STEPS)))
        m=jax.tree.map(lambda a,b:.9*a+.1*b,m,d); v=jax.tree.map(lambda a,b:.99*a+.01*b*b,v,d)
        return jax.tree.map(lambda p,a,b:p-lr*(a/(1-.9**t)/(jnp.sqrt(b/(1-.99**t))+1e-8)+.01*p),P,m,v),m,v
    val=jax.jit(loss); hist=[[0,float(val(P,VAL))]]
    for t in range(1,STEPS+1):
        P,m,v=step(P,m,v,X[g.integers(0,len(X),B)],float(t))
        if t in(25,50) or t%100==0: hist.append([t,round(float(val(P,VAL)),4)])
    acc=float((f(P,QX)[:,-1].argmax(-1)==QY).mean()); ff=jax.jit(f); s=enc("Lily has a red ball."); r=random.Random(5)
    for _ in range(32):
        x=np.zeros((1,T),np.int32); x[0,:len(s)]=s; p=np.array(jax.nn.softmax(ff(P,jnp.array(x))[0,len(s)-1]/.7),np.float64); s.append(r.choices(range(V),p)[0])
    return hist,acc,"".join(vocab[i] for i in s),sum(a.size for a in P.values())
if sys.argv[1]=="run":
    i,n=int(sys.argv[2]),int(sys.argv[3]); out={}; cost=lambda k:(lambda c:c["L"]*c["D"])({**BASE,**VAR[k]}); names=sorted(VAR,key=lambda k:-cost(k))[i::n]
    for k in names:
        t0=time.time(); rs=[train({**BASE,**VAR[k]},s) for s in range(SEEDS)]
        out[k]=dict(cfg={**BASE,**VAR[k]},params=rs[0][3],hist=[[a[0],round(sum(q[0][j][1] for q in rs)/SEEDS,4)] for j,a in enumerate(rs[0][0])],final=[q[0][-1][1] for q in rs],acc=[q[1] for q in rs],sample=rs[0][2])
        print(k,out[k]["params"],out[k]["final"],out[k]["acc"],round(time.time()-t0),out[k]["sample"][20:110].replace("\n","/"),flush=True)
        json.dump(out,open(f"runs_{i}.json","w"))
