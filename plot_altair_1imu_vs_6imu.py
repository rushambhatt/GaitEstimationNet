"""Make slide-ready FSR-vs-CNN stance plots from large Altair/RapidMiner prediction CSVs.

Read only required columns. Each side must use the same held-out participant and
trial in the 1-IMU and 6-IMU files. Different legs may use different trials,
which will be labeled explicitly when that happens.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TIME = 'Last time_s in window'
KEYS = ['subject_id', 'trial_id', TIME]

def load(path, leg):
    target = f'{leg}_target'
    pred = f'prediction({target})'
    cols = KEYS + [target, pred]
    try:
        df = pd.read_csv(path, usecols=cols)
    except ValueError as exc:
        raise ValueError(f'{path} does not have expected Altair columns {cols}: {exc}') from exc
    df = df.rename(columns={TIME:'time_s',target:'ref',pred:'pred'})
    df['time_s'] = pd.to_numeric(df['time_s'], errors='coerce')
    for c in ['ref','pred']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=['subject_id','trial_id','time_s']).copy()
    df['subject_id'] = df['subject_id'].astype(str)
    df['trial_id'] = df['trial_id'].astype(str)
    df = df.sort_values(['subject_id','trial_id','time_s']).drop_duplicates(['subject_id','trial_id','time_s'])
    return df

def all_keys(df):
    return set(zip(df.subject_id, df.trial_id))

def paired(one, six, subject=None, trial=None):
    shared = sorted(all_keys(one)&all_keys(six))
    if subject is not None:
        shared = [p for p in shared if p[0].lower()==subject.lower()]
    if trial is not None:
        shared = [p for p in shared if p[1]==trial]
    return shared

def match(one,six,key,start,seconds):
    subject, trial = key
    a=one[(one.subject_id==subject)&(one.trial_id==trial)].copy()
    b=six[(six.subject_id==subject)&(six.trial_id==trial)].copy()
    a=a[(a.time_s>=start)&(a.time_s<=start+seconds)].copy()
    b=b[(b.time_s>=start)&(b.time_s<=start+seconds)].copy()
    if len(a)<2 or len(b)<2:
        raise ValueError(f'Not enough paired predictions for {subject} / {trial} at {start}–{start+seconds:.1f} s.')
    da = np.diff(a.time_s.to_numpy());db=np.diff(b.time_s.to_numpy())
    dt = float(np.nanmedian(np.r_[da,db]))
    tolerance = min(0.06, max(0.003,dt*.55))
    a=a[['time_s','ref','pred']].rename(columns={'ref':'ref1','pred':'pred1'})
    b=b[['time_s','ref','pred']].rename(columns={'ref':'ref6','pred':'pred6'})
    m=pd.merge_asof(a.sort_values('time_s'),b.sort_values('time_s'),on='time_s',direction='nearest',tolerance=tolerance)
    m=m.dropna(subset=['pred1','pred6'])
    if m.empty:
        raise ValueError('The 1-IMU and 6-IMU predictions do not align in time. Check timestamps and trial IDs.')
    r1=m.ref1.to_numpy();r6=m.ref6.to_numpy()
    v1=np.isin(r1,[0,1]);v6=np.isin(r6,[0,1]);both=v1&v6
    if np.any(r1[both]!=r6[both]):
        raise ValueError(f'FSR reference labels disagree for {subject}/{trial}. Check source files.')
    # Only shade / plot reference where the reference is valid in BOTH datasets
    ref=np.where(both,r1,np.nan)
    m['reference']=ref
    return m

def runs(mask):
    m=np.r_[False,np.asarray(mask,dtype=bool),False]
    starts=np.flatnonzero(np.diff(m.astype(int))==1)
    ends=np.flatnonzero(np.diff(m.astype(int))==-1)
    return zip(starts,ends)

def draw(ax, data, title):
    t=data.time_s.to_numpy();y=data.reference.to_numpy();p1=data.pred1.to_numpy();p6=data.pred6.to_numpy()
    wrong=np.isfinite(y)&((p1!=y)|(p6!=y))
    if len(t)>1:
        dt=np.median(np.diff(t))
    else:dt=.1
    first=True
    for i,j in runs(wrong):
        xend=t[j] if j<len(t) else t[-1]+dt
        ax.axvspan(t[i],xend,color='#f8766d',alpha=.20,lw=0,label='At least one model incorrect' if first else None)
        first=False
    ax.step(t,y,where='post',color='#111111',ls='--',lw=2.4,label='FSR reference')
    ax.step(t,p1,where='post',color='#0072B2',ls=':',lw=2.1,label='1 IMU (Right Foot)')
    ax.step(t,p6,where='post',color='#D55E00',ls='-.',lw=1.8,label='6 IMUs')
    ax.set_title(title,fontsize=11)
    ax.set_ylim(-.22,1.22)
    ax.set_yticks([0,1],['Swing','Stance'])
    ax.grid(axis='x',alpha=.2)
    ax.legend(loc='upper right',fontsize=8,ncol=2)
    valid=int(np.isfinite(y).sum());errors=int(wrong.sum());print(f'{title}: matched {len(data)} windows; {valid} validated reference samples; {errors} shaded mismatch samples')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--one-left',required=True)
    p.add_argument('--one-right',required=True)
    p.add_argument('--six-left',required=True)
    p.add_argument('--six-right',required=True)
    p.add_argument('--subject',default=None,help='Held-out participant, e.g. Chethan')
    p.add_argument('--trial',default=None,help='Exact trial_id common to all four files, if possible')
    p.add_argument('--start',type=float,default=30)
    p.add_argument('--seconds',type=float,default=12)
    p.add_argument('--output',default='slide_15_1imu_vs_6imu.png')
    p.add_argument('--list-trials',action='store_true',help='Print matching trials and exit')
    args=p.parse_args()
    oneL=load(args.one_left,'left');oneR=load(args.one_right,'right')
    sixL=load(args.six_left,'left');sixR=load(args.six_right,'right')
    sharedL=paired(oneL,sixL,args.subject,args.trial)
    sharedR=paired(oneR,sixR,args.subject,args.trial)
    print('Shared left-leg trials (1 vs 6):',*sharedL,sep='\n  ')
    print('Shared right-leg trials (1 vs 6):',*sharedR,sep='\n  ')
    if args.list_trials:return
    if not sharedL or not sharedR:
        raise SystemExit('No matching 1-IMU/6-IMU trial for one or both legs. Use --list-trials to inspect choices.')
    both=sorted(set(sharedL)&set(sharedR))
    if both:
        keyL=keyR=both[0]
    else:
        # Never claim both legs came from the same trial if they did not.
        common_subjects=sorted({x[0] for x in sharedL}&{x[0] for x in sharedR})
        if not common_subjects:
            raise SystemExit('No participant has matching comparison trials for BOTH legs. Specify different input files or use separate single-leg figures.')
        who=common_subjects[0]
        keyL=next(x for x in sharedL if x[0]==who)
        keyR=next(x for x in sharedR if x[0]==who)
        print('NOTE: Left/right panels use different trials from the same held-out participant.')
    try:
        left=match(oneL,sixL,keyL,args.start,args.seconds)
        right=match(oneR,sixR,keyR,args.start,args.seconds)
    except ValueError as exc:
        raise SystemExit(str(exc))
    fig,axs=plt.subplots(2,1,figsize=(12,6.4),sharex=True)
    draw(axs[0],left,f'Left leg | {keyL[0]} | {keyL[1]}')
    draw(axs[1],right,f'Right leg | {keyR[0]} | {keyR[1]}')
    axs[1].set_xlabel('Recording time (seconds)')
    fig.suptitle('Held-out FSR stance/swing vs. Altair CNN predictions: 1 vs 6 IMUs',fontsize=12)
    fig.tight_layout()
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=240,bbox_inches='tight')
    pdf=out.with_suffix('.pdf');fig.savefig(pdf,bbox_inches='tight')
    print(f'Saved: {out} and {pdf}')

if __name__=='__main__':main()
