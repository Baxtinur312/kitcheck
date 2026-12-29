from fitting import *
import functools

def state_table():
    good=[tuple(x) for x in P]
    repeated=set();unexpected=set()
    for s in good:
        for j in range(4):
            for v in range(10):
                if s[j]==v:continue
                t=s[:j]+(v,)+s[j+1:]
                (repeated if v<4 else unexpected).add(t)
    assert len(good)==24 and len(repeated)==144 and len(unexpected)==576
    cases=np.asarray(good+sorted(repeated)+sorted(unexpected),int)
    weight=np.log(np.repeat([.5/24,.25/144,.25/576],[24,144,576]))
    return cases,weight
STATES,PRIOR=state_table()
def columns(roster):
    assert len(set(roster))==4 and min(roster)>=0 and max(roster)<10
    return np.asarray(sorted(roster)+sorted(set(range(10))-set(roster)))

def weights(z):
    e=z[np.arange(4),STATES].sum(1)+PRIOR
    return softmax(e)

def entropy(x):return -(x*np.log(np.maximum(x,1e-30))).sum(-1)

def acquisition(logits,roster,masks):
    cols=columns(roster)
    z=logits[:,cols];p=weights(z)
    good=np.array([np.bincount(STATES[:24,j],p[:24],minlength=10) for j in range(4)])
    bad=np.array([np.bincount(STATES[24:,j],p[24:],minlength=10) for j in range(4)])
    value=np.maximum(good,bad).sum(-1)
    return dict(chosen=int(value.round(12).argmax()),first=0,
      area=int(masks.sum((-1,-2)).argmin()),entropy=int(entropy(softmax(z,axis=1)).argmax()),
      marginal=int(entropy(good+bad).argmax()))

def complete(logits,roster):
    return float(weights(logits[:,columns(roster)])[:24].sum())

def update(logits,roster,slot,new):
    z=logits.copy();z[slot]=new
    return complete(z,roster)

def calibration():
    return json.loads((R/'fit.json').read_text())

def neural_logits(inputs,view='masked',net=None):
    raw=forward(net if net is not None else net_session(),inputs).astype(float)
    return raw/calibration()['cnn'][view]['temp']
