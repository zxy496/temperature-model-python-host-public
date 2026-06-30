# -*- coding: utf-8 -*-
import os, glob
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import rcParams
rcParams['font.sans-serif']=['SimHei','Microsoft YaHei','DejaVu Sans']
rcParams['axes.unicode_minus']=False

T=chr(0x6e29)+chr(0x5ea6)
PW=chr(0x52a0)+chr(0x70ed)+chr(0x529f)+chr(0x7387)
LB=chr(0x9762)+chr(0x677f)+T
CT=chr(0x28)+chr(0x4e3b)+chr(0x29)+'AD7_'+T
RINGS=['AD1_'+T,'AD2_'+T,'AD3_'+T,'AD4_'+T,'AD5_'+T,'AD6_'+T]
DD='D:/MyData/prdk/Downloads/'+chr(0x8f6f)+chr(0x4ef6)+chr(0x9a8c)+chr(0x8bc1)+'0508-'+chr(0x526f)+chr(0x672c)
FD='F:/'+T+chr(0x6a21)+chr(0x578b)+'/python'+chr(0x4e0a)+chr(0x4f4d)+chr(0x673a)+chr(0x4ee3)+chr(0x7801)

def build_features(df):
    feat=pd.DataFrame(index=df.index)
    for c in RINGS: feat[c]=df[c]
    feat[CT]=df[CT]
    ra=df[RINGS].values
    feat[chr(65)+chr(68)+chr(109)+chr(97)+chr(120)]=ra.max(axis=1)
    feat[chr(65)+chr(68)+chr(109)+chr(105)+chr(110)]=ra.min(axis=1)
    AX=chr(65)+chr(68)+chr(109)+chr(97)+chr(120); AN=chr(65)+chr(68)+chr(109)+chr(105)+chr(110)
    feat[AX+chr(95)+AN]=feat[AX]-feat[AN]
    CR=chr(67)+chr(101)+chr(110)+chr(116)+chr(101)+chr(114)+chr(95)+chr(82)+chr(105)+chr(110)+chr(103)
    feat[CR]=df[CT]-ra.mean(axis=1)
    RS=chr(82)+chr(105)+chr(110)+chr(103)+chr(95)+chr(83)+chr(116)+chr(100)
    feat[RS]=ra.std(axis=1)
    feat[PW]=df[PW]
    feat[chr(80)+chr(87)+chr(95)+chr(82)+chr(111)+chr(108)+chr(108)+chr(54)+chr(48)]=df[PW].rolling(60,min_periods=1).sum()
    feat[chr(80)+chr(87)+chr(95)+chr(69)+chr(77)+chr(65)+chr(49)+chr(50)+chr(48)]=df[PW].ewm(span=120,adjust=False).mean()
    feat[chr(65)+chr(68)+chr(55)+chr(95)+chr(100)+chr(84)+chr(53)]=df[CT].diff(5).fillna(0)
    feat[AX+chr(95)+chr(100)+chr(84)+chr(53)]=feat[AX].diff(5).fillna(0)
    feat[AX+chr(95)+AN+chr(95)+chr(100)+chr(84)+chr(53)]=feat[AX+chr(95)+AN].diff(5).fillna(0)
    feat[RS+chr(95)+chr(100)+chr(84)+chr(53)]=feat[RS].diff(5).fillna(0)
    feat[CR+chr(95)+chr(100)+chr(84)+chr(53)]=feat[CR].diff(5).fillna(0)
    feat[PW+chr(95)+chr(100)+chr(84)+chr(53)]=df[PW].diff(5).fillna(0)
    return feat

def plot_feature_overview(df,feat,title,out_path):
    fig=plt.figure(figsize=(18,14))
    gs=gridspec.GridSpec(3,3,figure=fig)
    ax0=fig.add_subplot(gs[0,:])
    for c in RINGS: ax0.plot(df.index,feat[c],alpha=0.6,lw=0.8,label=c)
    ax0.plot(df.index,feat[CT],color=chr(107),lw=1.2,label=chr(65)+chr(68)+chr(55))
    ax0.plot(df.index,df[LB],color=chr(114),lw=1.5,ls=chr(45)+chr(45),label=chr(84)+chr(97)+chr(114)+chr(103)+chr(101)+chr(116))
    ax0.legend(ncol=8,fontsize=7); ax0.set_title(title+chr(32)+chr(65)+chr(68)+chr(32)+chr(84)+chr(101)+chr(109)+chr(112))
    ax1=fig.add_subplot(gs[1,0])
    ax1.plot(feat[chr(65)+chr(68)+chr(109)+chr(97)+chr(120)])
    ax1.plot(feat[chr(65)+chr(68)+chr(109)+chr(105)+chr(110)])
    ax1.set_title(chr(65)+chr(68)+chr(109)+chr(97)+chr(120)+chr(32)+chr(47)+chr(32)+chr(65)+chr(68)+chr(109)+chr(105)+chr(110))
    ax2=fig.add_subplot(gs[1,1])
    ax2.plot(feat[chr(65)+chr(68)+chr(109)+chr(97)+chr(120)+chr(95)+chr(65)+chr(68)+chr(109)+chr(105)+chr(110)])
    ax2.set_title(chr(65)+chr(68)+chr(109)+chr(97)+chr(120)+chr(95)+chr(65)+chr(68)+chr(109)+chr(105)+chr(110))
    ax3=fig.add_subplot(gs[1,2])
    ax3.plot(feat[chr(67)+chr(101)+chr(110)+chr(116)+chr(101)+chr(114)+chr(95)+chr(82)+chr(105)+chr(110)+chr(103)])
    ax3.set_title(chr(67)+chr(101)+chr(110)+chr(116)+chr(101)+chr(114)+chr(95)+chr(82)+chr(105)+chr(110)+chr(103))
    ax4=fig.add_subplot(gs[2,0])
    ax4.plot(df[LB],color=chr(114)); ax4.set_title(chr(84)+chr(97)+chr(114)+chr(103)+chr(101)+chr(116))
    ax5=fig.add_subplot(gs[2,1])
    ax5.plot(feat[PW]); ax5.set_title(chr(80)+chr(87))
    ax6=fig.add_subplot(gs[2,2])
    ax6.plot(feat[chr(82)+chr(105)+chr(110)+chr(103)+chr(95)+chr(83)+chr(116)+chr(100)])
    ax6.set_title(chr(82)+chr(105)+chr(110)+chr(103)+chr(95)+chr(83)+chr(116)+chr(100))
    fig.tight_layout()
    fig.savefig(out_path,dpi=120,bbox_inches=chr(116)+chr(105)+chr(103)+chr(104)+chr(116))
    plt.close(fig)

def plot_feature_correlation(df,feat,title,out_path):
    cols=list(feat.columns)
    data=feat[cols].copy()
    data[LB]=df[LB]
    corr=data.corr()
    fig,ax=plt.subplots(figsize=(14,12))
    im=ax.imshow(corr.values,cmap=chr(99)+chr(111)+chr(111)+chr(108)+chr(119)+chr(97)+chr(114)+chr(109),vmin=-1,vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns,rotation=90,fontsize=7)
    ax.set_yticklabels(corr.columns,fontsize=7)
    fig.colorbar(im,ax=ax)
    ax.set_title(title+chr(32)+chr(67)+chr(111)+chr(114)+chr(114)+chr(101)+chr(108)+chr(97)+chr(116)+chr(105)+chr(111)+chr(110))
    for i in range(len(corr)):
        for j in range(len(corr.columns)):
            ax.text(j,i,chr(123)+chr(58)+chr(46)+chr(50)+chr(102)+chr(125)+chr(10).format(corr.values[i,j]),ha=chr(99)+chr(101)+chr(110)+chr(116)+chr(101)+chr(114),va=chr(99)+chr(101)+chr(110)+chr(116)+chr(101)+chr(114),fontsize=5)
    fig.tight_layout()
    fig.savefig(out_path,dpi=100,bbox_inches=chr(116)+chr(105)+chr(103)+chr(104)+chr(116))
    plt.close(fig)

def plot_diff_distribution(df,feat,title,out_path):
    diff_cols=[c for c in feat.columns if c.endswith(chr(100)+chr(84)+chr(53))]
    n=len(diff_cols)
    fig,axes=plt.subplots(2,n,figsize=(4*n,8))
    for i,c in enumerate(diff_cols):
        axes[0,i].plot(feat[c],lw=0.8)
        axes[0,i].set_title(c,fontsize=8)
        axes[1,i].hist(feat[c],bins=40,edgecolor=chr(107))
        axes[1,i].set_title(c+chr(32)+chr(100)+chr(105)+chr(115)+chr(116),fontsize=8)
    fig.suptitle(title+chr(32)+chr(100)+chr(84)+chr(53)+chr(32)+chr(100)+chr(105)+chr(115)+chr(116)+chr(114)+chr(105)+chr(98)+chr(117)+chr(116)+chr(105)+chr(111)+chr(110))
    fig.tight_layout()
    fig.savefig(out_path,dpi=100,bbox_inches=chr(116)+chr(105)+chr(103)+chr(104)+chr(116))
    plt.close(fig)

def process_csv(csv_path):
    stem=os.path.splitext(os.path.basename(csv_path))[0]
    out_dir=os.path.dirname(csv_path)
    df=pd.read_csv(csv_path,encoding=chr(117)+chr(116)+chr(102)+chr(45)+chr(56))
    df=df.reset_index(drop=True)
    feat=build_features(df)
    print(chr(70)+chr(101)+chr(97)+chr(116)+chr(32)+chr(115)+chr(104)+chr(97)+chr(112)+chr(101)+chr(58),feat.shape,chr(32)+chr(102)+chr(105)+chr(108)+chr(101)+chr(58),stem)
    p1=os.path.join(out_dir,stem+chr(95)+chr(111)+chr(118)+chr(101)+chr(114)+chr(118)+chr(105)+chr(101)+chr(119)+chr(46)+chr(112)+chr(110)+chr(103))
    plot_feature_overview(df,feat,stem,p1)
    print(chr(79)+chr(118)+chr(101)+chr(114)+chr(118)+chr(105)+chr(101)+chr(119)+chr(32)+chr(115)+chr(97)+chr(118)+chr(101)+chr(100)+chr(58),p1)
    p2=os.path.join(out_dir,stem+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(108)+chr(97)+chr(116)+chr(105)+chr(111)+chr(110)+chr(46)+chr(112)+chr(110)+chr(103))
    plot_feature_correlation(df,feat,stem,p2)
    print(chr(67)+chr(111)+chr(114)+chr(114)+chr(32)+chr(115)+chr(97)+chr(118)+chr(101)+chr(100)+chr(58),p2)
    p3=os.path.join(out_dir,stem+chr(95)+chr(100)+chr(105)+chr(102)+chr(102)+chr(100)+chr(105)+chr(115)+chr(116)+chr(46)+chr(112)+chr(110)+chr(103))
    plot_diff_distribution(df,feat,stem,p3)
    print(chr(68)+chr(105)+chr(102)+chr(102)+chr(32)+chr(115)+chr(97)+chr(118)+chr(101)+chr(100)+chr(58),p3)
    return feat,df

def main():
    csvs=sorted(glob.glob(os.path.join(DD,chr(42)+chr(46)+chr(99)+chr(115)+chr(118))))
    print(chr(70)+chr(111)+chr(117)+chr(110)+chr(100)+chr(32)+chr(67)+chr(83)+chr(86)+chr(115)+chr(58),len(csvs))
    if not csvs: print(chr(78)+chr(111)+chr(32)+chr(99)+chr(115)+chr(118)); return
    all_feats=[]
    for csv in csvs:
        feat,df=process_csv(csv)
        all_feats.append((os.path.basename(csv),feat,df))
    if len(all_feats)>1:
        fig,axes=plt.subplots(len(all_feats),1,figsize=(18,5*len(all_feats)),sharex=False)
        if len(all_feats)==1: axes=[axes]
        for idx,(nm,ft,df) in enumerate(all_feats):
            ax=axes[idx]
            for c in RINGS: ax.plot(ft[c],alpha=0.5,lw=0.8,label=c)
            ax.plot(ft[CT],color=chr(107),lw=1.0)
            ax.plot(df[LB],color=chr(114),lw=1.5,ls=chr(45)+chr(45))
            ax.set_title(nm)
        fig.tight_layout()
        cmp_p=os.path.join(DD,chr(99)+chr(111)+chr(109)+chr(112)+chr(97)+chr(114)+chr(101)+chr(95)+chr(111)+chr(118)+chr(101)+chr(114)+chr(118)+chr(105)+chr(101)+chr(119)+chr(46)+chr(112)+chr(110)+chr(103))
        fig.savefig(cmp_p,dpi=110,bbox_inches=chr(116)+chr(105)+chr(103)+chr(104)+chr(116))
        plt.close(fig)
        print(chr(67)+chr(111)+chr(109)+chr(112)+chr(97)+chr(114)+chr(101)+chr(32)+chr(115)+chr(97)+chr(118)+chr(101)+chr(100)+chr(58),cmp_p)

if __name__==chr(95)+chr(95)+chr(109)+chr(97)+chr(105)+chr(110)+chr(95)+chr(95):
    main()
