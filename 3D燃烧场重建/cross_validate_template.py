import torch, numpy as np, pandas as pd, os, random, sys, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '.')
from model import SootPINN
from trainer import Trainer
from config import TRAIN, MODEL, CONSTANTS, LAMBDA, E_M_LAMBDA
BASEDIR = r'C:\Users\Lenovo\Desktop\代码复现'
EXCEL = os.path.join(BASEDIR, 'Soot temperature and volume fraction field predictions vialine-of-sight soot integral radiation equation informed neuralnetworks in laminar sooting flames', '火焰中心线轴向扫描 过量空气系数1.3.xlsx')
SEED=42
random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
