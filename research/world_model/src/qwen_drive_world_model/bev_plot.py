"""Draw vector maps and object boxes in a shared BEV style."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
import numpy as np


COLORS=('#ff8a00','#eb3b5a','#20bf6b','#8d6e63')


def local_xy(points,pose):
    delta=points[:,:2]-pose[:2]
    c,s=np.cos(pose[2]),np.sin(pose[2])
    return np.stack((c*delta[:,0]+s*delta[:,1],-s*delta[:,0]+c*delta[:,1]),-1)


def draw_map(ax,features,pose):
    for kind,subtype,points in features:
        xy=local_xy(points,pose)
        if not len(xy) or np.any(xy.min(0)>[33,18]) or np.any(xy.max(0)<[-33,-18]):
            continue
        view=np.c_[-xy[:,1],xy[:,0]]
        if kind in (8,9,10) and len(view)>=3:
            color={8:'#4bb7ae',9:'#f9ad6a',10:'#8bc34a'}[kind]
            ax.add_patch(Polygon(view,facecolor=color,edgecolor=color,alpha=.16,lw=.6,zorder=1,clip_on=True))
        elif kind in (3,4,5):
            color={3:'#c3cdd7',4:'#ffbf00' if subtype>=4 else '#aebbc8',5:'#e76145'}[kind]
            style=(0,(3,3)) if kind==3 or (kind==4 and subtype in (1,4,5)) else '-'
            ax.plot(view[:,0],view[:,1],color=color,lw=.65 if kind==3 else .95,
                    ls=style,alpha=.8,zorder=1,solid_capstyle='round',clip_on=True)


def draw_boxes(ax,boxes,classes,keep,pose):
    centers=local_xy(boxes,pose)
    for i in np.flatnonzero(keep):
        x,y=centers[i];length,width=boxes[i,2:4];angle=boxes[i,4]-pose[2]
        if abs(x)>32+length or abs(y)>17+width:
            continue
        vertices=np.array([[length/2,width/2],[length/2,-width/2],[-length/2,-width/2],[-length/2,width/2]])
        c,s=np.cos(angle),np.sin(angle)
        vertices=vertices@np.array([[c,s],[-s,c]])+centers[i]
        vertices=np.c_[-vertices[:,1],vertices[:,0]]
        color=COLORS[int(classes[i])]
        ax.add_patch(Polygon(vertices,facecolor=color,edgecolor='none',alpha=.18,zorder=3,clip_on=True))
        ax.add_patch(Polygon(vertices,facecolor='none',edgecolor=color,lw=1.05,zorder=4,joinstyle='round',clip_on=True))
        front=vertices[:2].mean(0);center=np.array([-y,x])
        ax.plot([center[0],front[0]],[center[1],front[1]],color=color,lw=.85,zorder=4,clip_on=True)


def panel(ax,features,boxes,classes,keep,pose,title,font):
    ax.set_facecolor('#fbfcfd')
    ax.set(xlim=(-15,15),ylim=(-30,30),aspect='equal',xticks=[],yticks=[])
    for spine in ax.spines.values():
        spine.set_color('#d7dde4');spine.set_linewidth(.7)
    for radius in (10,20):
        ax.add_patch(Circle((0,0),radius,fill=False,edgecolor='#e8edf2',lw=.55,zorder=0))
    draw_map(ax,features,pose)
    draw_boxes(ax,boxes,classes,keep,pose)
    ego=np.array([[-.92,-2.3],[-.92,1.4],[-.5,2.3],[.5,2.3],[.92,1.4],[.92,-2.3]])
    ax.add_patch(Polygon(ego,facecolor='white',edgecolor='#27313b',lw=1.,zorder=6))
    ax.annotate('',xy=(0,5),xytext=(0,2.7),arrowprops=dict(arrowstyle='-|>',color='#27313b',lw=1.),zorder=6)
    ax.set_title(title,fontproperties=font,fontsize=12,color='#2f3437',pad=9)


from pathlib import Path
import struct
from .protos import womd_pb2
from .waymo.motion_gt import ego_pose_from_state,global_to_ego,scenario_map_features

def map_for(record, anchor):
    with Path(record['path']).open('rb') as handle:
        handle.seek(record['offset'])
        size, = struct.unpack('<Q', handle.read(8))
        handle.read(4)
        scenario = womd_pb2.Scenario.FromString(handle.read(size))
    if scenario.scenario_id != record['scene']:
        raise ValueError('scene and TFRecord offset differ')
    pose = ego_pose_from_state(scenario.tracks[scenario.sdc_track_index].states[anchor])
    return [(f.kind, f.subtype, global_to_ego(f.points, pose))
            for f in scenario_map_features(scenario) if len(f.points)]


def select_rows(scene):
    _, first = np.unique(scene, return_index=True)
    first.sort()
    return first[np.linspace(0, len(first)-1, 5, dtype=int)]

