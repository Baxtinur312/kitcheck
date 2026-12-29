from pathlib import Path
from statistics import median
import csv, random, sys, math
BASE=Path(__file__).resolve().parent/'pilot'

def design():
    rng=random.Random(32184)
    rows=[];keys=[]
    for j,light in enumerate(('diffuse','side','dim')):
        kinds=(['good']*5+['duplicate']*(3-j%2)+['outside']*(2+j%2))
        rng.shuffle(kinds)
        for kind in kinds:
            i=len(rows)+1
            digits=rng.sample('0123456789',5)
            expected=''.join(sorted(digits[:4]))
            actual=digits[:4]
            a,b=rng.sample(range(4),2)
            if kind=='duplicate':actual[a]=actual[b]
            if kind=='outside':actual[a]=digits[4]
            rows.append(dict(trial=i,light=light,expected=' '.join(expected),
                first='manual' if i%2 else 'station',score_or_REJECT='',station_seconds='',
                manual_seconds='',visible_seconds='',station_human_final='',manual_final='',notes=''))
            keys.append(dict(trial=i,actual_left_to_right=' '.join(actual),truth=kind))
    return rows,keys

def make():
    BASE.mkdir(exist_ok=False)
    for file,rows in zip(('operator.csv','private_setup.csv'),design()):
        with (BASE/file).open('x',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

def summarize(rows):
    original,keys=design()
    if len(rows)!=30:raise ValueError('Include all 30 trials in order')
    hit=reject=good=wrong=err_assisted=err_manual=0
    for row,base,key in zip(rows,original,keys):
        if any(row[k]!=str(base[k]) for k in ('trial','light','expected','first')):
            raise ValueError('Do not change the assigned trial, roster or order')
        real=key['truth']=='good'
        t=row['score_or_REJECT'].strip()
        if t=='REJECT':reject+=1
        else:
            p=float(t)
            if not 0<=p<=1:raise ValueError('Invalid score')
            hit+=int((p>=.5)==real)
            good+=int(p>=.99 and real);wrong+=int(p>=.99 and not real)
        for k in ('station_seconds','manual_seconds','visible_seconds'):
            x=float(row[k])
            if not math.isfinite(x) or x<=0:raise ValueError('Need elapsed seconds for all methods')
        for k in ('station_human_final','manual_final'):
            if row[k] not in ['match','mismatch']:raise ValueError('Use match or mismatch')
        err_assisted+=int((row['station_human_final']=='match')!=real)
        err_manual+=int((row['manual_final']=='match')!=real)
    med=[median(float(r[k]) for r in rows) for k in ('station_seconds','manual_seconds','visible_seconds')]
    return dict(binary_correct_of_30=hit,rejected=reject,useful_of_15=good,wrong_of_15=wrong,
                median_seconds_station_manual_visible=med,assisted_manual_human_errors=[err_assisted,err_manual],
                engineering=hit>=27 and good>=12 and wrong==0,time_target=med[0]<=.8*med[1] and err_assisted<=err_manual)

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:make()
    elif len(sys.argv)==2:
        with Path(sys.argv[1]).open(newline='',encoding='utf-8-sig') as f:print(summarize(list(csv.DictReader(f))))
    else:raise SystemExit('Use a completed copy of pilot/operator.csv as argument.')
