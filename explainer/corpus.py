"""Small rule-made children's stories. Facts repeat later, so the model must look back."""
import random
GIRLS=["Lily","Mia","Anna","Sue"]; BOYS=["Tom","Ben","Max","Sam"]
COLORS=["red","blue","green","yellow","pink","black"]
THINGS=["ball","kite","hat","car","book","cup","boat","box"]
PETS=["dog","cat","bird","rabbit"]; PLACES=["park","garden","school","beach","forest","house"]
FEEL=["happy","sad","tired","hungry","scared"]; FOOD=["cake","apple","bread","soup"]
def madeup(r): return "".join(r.choice("bcdfghjklmnprstvwyz")+r.choice("aeiou") for _ in range(r.randint(2,3))).capitalize()
def person(r,used,rare):
    if rare and r.random()<.3: return madeup(r),r.choice(["he","she"])
    n=r.choice([x for x in GIRLS+BOYS if x not in used]); return n,"she" if n in GIRLS else "he"
def story(r,rare=True):
    a,pa=person(r,[],rare); b,pb=person(r,[a],rare)
    c1,c2=r.sample(COLORS,2); t1,t2=r.sample(THINGS,2); pl=r.choice(PLACES)
    P=str.capitalize; pos={"he":"his","she":"her"}; s=[]
    k=r.random()
    if k<.6:
        s+=[f"{a} has a {c1} {t1}.",f"{b} has a {c2} {t2}."]
        q=[f"The {t1} is {c1}.",f"The {t2} is {c2}.",f"{a} likes the {c1} {t1}.",f"{b} likes the {c2} {t2}.",
           f"{a} and {b} play in the {pl}.",f"{b} wants to play with the {c1} {t1}.",f"{a} wants to play with the {c2} {t2}."]
        s+=r.sample(q,r.randint(3,5))
    elif k<.8:
        pet=r.choice(PETS); f=r.choice(FEEL)
        s+=[f"{a} has a little {c1} {pet}.",f"The {pet} is {f}."]
        fix={"happy":f"{P(pa)} plays with the {pet}.","sad":f"{P(pa)} gives the {pet} a hug.","tired":f"The {pet} wants to sleep.",
             "hungry":f"{P(pa)} gives the {pet} some {r.choice(FOOD)}.","scared":f"The {pet} hides in the {r.choice(THINGS[-1:]+['house'])}."}[f]
        s+=[fix,f"{a} loves {pos[pa]} {c1} {pet}.",f"Now the {pet} is happy."]
    else:
        s+=[f"One day, {a} went to the {pl}.",f"{P(pa)} found a {c1} {t1} in the {pl}.",f"{P(pa)} was very happy.",
            f"Then {pa} saw {b}.",f"{b} was looking for a {c1} {t1}.",f"{a} gave the {t1} to {b}.",r.choice([f"{P(pb)} said thank you.",f"They went home from the {pl}."])]
    return " ".join(s)+"\n"
