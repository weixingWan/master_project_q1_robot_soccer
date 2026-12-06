"""Measure whole demonstrated strikes and their feedback strength on matched MuJoCo starts."""
from pathlib import Path
import json,os,sys
import numpy as np
import torch
D=Path(__file__).resolve().parent;M=D.parent/'kicking-field-gaits/motion'
sys.path.insert(0,str(M));sys.path.insert(0,str(M.parent))
import shots,fast_shot
from train import read,dump,prev,starts
# Motions are from the earlier verified bank. Gains control live policy feedback around each motion.
OPTIONS={3:[(82,.85),(79,.85),(90,.85),(435,.85),(275,.85),(236,.85),(82,.2),(82,1.3),(79,.2),(435,.2)],
         7:[(150,.85),(146,.85),(148,.85),(404,.85),(339,.85),(286,.85),(150,.2),(150,1.3),(146,.2),(404,.2)]}
def name(m,g):return f'm{m}-g{g:g}'
old=D.parent/'kicking-flight-study/candidate'
prev.prior.PANELS.update({'mid-fit':(32_600_000,[6,14,7,15]*8,'train'),
                          'mid-final':(32_850_000,[6,14,7,15]*12+[0,1,2,3,4,5,8,9,10,11,12,13,16,17,20,23],'train')})
def run():
    torch.set_num_threads(1);os.environ['Q1_MOTION_BANK']='extended-v1';shots.init()
    for n in range(10):
        for l,st in starts('mid-fit'):
            idx,gain=OPTIONS[l//2][n];shots.c.gain=gain
            phase=D/'mid-fit'/name(idx,gain);(phase/str(idx)).mkdir(parents=True,exist_ok=True)
            fast_shot.evaluate((str(phase),l,st,idx))
        print('completed options',n+1,flush=True)
if __name__=='__main__':run()
