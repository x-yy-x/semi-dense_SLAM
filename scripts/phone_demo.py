"""在仓库根目录运行，按视频名输出离线跟踪数据及无声 MP4。"""
import argparse
import csv
import json
import os
import shutil
import subprocess as sp
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

APP = Path('build/src/app/Release/slam_app.exe')


def process(video, camera, encoder):
    cap = cv.VideoCapture(str(video))
    cap.set(cv.CAP_PROP_ORIENTATION_AUTO, 0)
    if not cap.isOpened():
        raise ValueError(f'无法打开视频 {video}')
    w, h = int(cap.get(3)), int(cap.get(4))
    fps = cap.get(5)
    if not (w and h and fps > 0):
        raise ValueError('无法获取视频尺寸或帧率')
    auto = camera is None
    if auto:
        camera = Path('config/camera_phone_photo.yaml')
    fs = cv.FileStorage(str(camera), cv.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise ValueError(f'找不到标定文件 {camera}')
    cw, ch = (fs.getNode(k).real() for k in ('image_width','image_height'))
    estimate = auto and abs(w/h - 16/9) < .01 and abs(cw/ch - 4/3) < .01
    if not estimate and abs(w*ch/(h*cw)-1) > .01:
        raise ValueError(f'{video.name} 为 {w}×{h}，与标定宽高比不符。请用 --camera 指定匹配的参数。')
    root = Path('results/phone') / video.stem
    root.mkdir(parents=True, exist_ok=True)
    size = (640,round(640*h/w))
    K = fs.getNode('camera_matrix').mat().astype(float)
    D = fs.getNode('distortion_coefficients').mat()
    fs.release()
    if estimate:
        # 假设录像保留照片横向视场，上下等量裁切，再等比缩放。
        crop_h = cw*h/w
        K[1,2] -= (ch-crop_h)/2
        K[:2] *= w/cw
        cw, ch = w, h
        camera = root/'estimated_16x9.yaml'
        output = cv.FileStorage(str(camera), cv.FILE_STORAGE_WRITE)
        try:
            output.writeComment('Estimated from centered crop of photo calibration. Not video-calibrated.')
            output.write('image_width',w)
            output.write('image_height',h)
            output.write('camera_matrix',K)
            output.write('distortion_coefficients',D)
        finally:
            output.release()
        print('16:9 视频采用中心裁切估算内参，未校正额外变焦或电子防抖。')
    K[0] *= size[0]/cw
    K[1] *= size[1]/ch
    R = cv.getOptimalNewCameraMatrix(K,D,size,0,size)[0]
    maps = cv.initUndistortRectifyMap(K,D,None,R,size,cv.CV_16SC2)
    sp.run([str(APP),'--source=video',f'--path={video}',f'--camera={camera}',
            '--display=0',f'--output={root}'],check=True)
    with (root/'tracking.csv').open() as f:
        rows = list(csv.DictReader(f))
    poses = np.loadtxt(root/'traj.txt',ndmin=2)
    n = len(rows)
    if n < 2 or n != len(poses) or not np.isfinite(poses).all() or not np.allclose(
            poses[:,0],[float(t['timestamp']) for t in rows],rtol=0,atol=1e-5):
        raise ValueError('跟踪记录与轨迹不一致')
    counts = Counter(t['state'] for t in rows)
    summary = dict(frames=n, fps=fps, size=[w,h], calibration=str(camera), estimated_crop=estimate, states=counts,
                   tracking_fraction=(counts['TRACK']+counts['FLOW'])/(n-1))
    (root/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    np.savetxt(root/'valid_traj.txt',poses[[r['state']!='LOST' for r in rows]],fmt='%.6f')
    print(summary,flush=True)
    render(root,cap,rows,poses,maps,size,fps,encoder,estimate)


def main():
    os.chdir(Path(__file__).resolve().parents[1])
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('videos',nargs='*',type=Path)
    cli.add_argument('--camera',type=Path,help='指定标定文件时严格匹配画幅')
    args = cli.parse_args()
    videos = args.videos or [p for p in [Path('data/phone/corridor.mp4'),Path('data/phone/loop.mp4')] if p.is_file()]
    if not videos:
        cli.error('请将 corridor.mp4 或 loop.mp4 放入 data/phone，或拖放视频到启动器。')
    encoder = shutil.which('ffmpeg')
    if not APP.exists() or not encoder:
        cli.error('需要 Release 版 slam_app 和 PATH 中的 FFmpeg')
    failed = False
    for video in videos:
        try:
            process(video,args.camera,encoder)
        except (ValueError,OSError,sp.CalledProcessError,cv.error) as error:
            print(video,error)
            failed = True
    return int(failed)


def markers(gray,scale):
    g=cv.GaussianBlur(gray,(5,5),1)
    u=cv.Sobel(g,cv.CV_32F,1,0,scale=.125)
    v=cv.Sobel(g,cv.CV_32F,0,1,scale=.125)
    m=cv.magnitude(u,v)
    y,x=np.nonzero(m>=10)
    ok=(x>=2)&(x<gray.shape[1]-2)&(y>=2)&(y<gray.shape[0]-2)
    x,y=x[ok],y[ok]
    a,b=u[y,x],v[y,x]
    dx=np.where(abs(a)<.41421356*abs(b),0,np.sign(a)).astype(int)
    dy=np.where(abs(b)<.41421356*abs(a),0,np.sign(b)).astype(int)
    ok=(m[y,x]>=m[y+dy,x+dx])&(m[y,x]>m[y-dy,x-dx])
    x,y=x[ok],y[ok]
    # Thin the gradient maxima for the display only.
    ix=np.argsort(-m[y,x])
    pick=np.unique((y[ix]//12)*64+x[ix]//12,return_index=True)[1]
    return np.rint(np.c_[x[ix[pick]],y[ix[pick]]]*scale+(scale-1)/2).astype(int)


def render(root,cap,rows,poses,maps,size,fps,encoder,estimate,panels=None):
    online='segment' in rows[0]
    n=len(rows)
    width=round(648*size[0]/size[1])
    bg='#0b1522'; panel='#132235'; fg='#eef5ff'; dim='#a5b9d0'; mint='#47edc6'; red='#ff8769'
    @lru_cache(None)
    def font(sz,bold):
        return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',sz)
    def label(x,y,s,sz,c=fg,b=False,anchor='lm'):
        draw.text((x,y),s,font=font(sz,b),fill=c,anchor=anchor)
    base=Image.new('RGB',(1600,900),bg)
    draw=ImageDraw.Draw(base)
    draw.rounded_rectangle((30,29,37,64),3,fill=mint)
    label(55,45,'单目视觉里程计' if panels is None else ('半稠密逐帧建图' if online else '半稠密离线建图'),32,fg,True)
    label(325,47,'实拍   /   收敛深度反馈与帧间跟踪' if online else '实拍   /   直接法与光流辅助跟踪',22,dim)
    label(1182,47,f'处理尺寸 640 × {size[1]}   /   {fps:.2f} FPS 输入',19,dim,False,'rm')
    draw.rounded_rectangle((1205,88,1570,735),18,fill=panel)
    label(1230,126,'相机轨迹',25,fg,True)
    label(1546,126,'X–Z 投影',18,dim,False,'rm')
    for i in range(7):
        k=1236+50*i
        draw.line((k,173,k,473),fill='#283c51')
        draw.line((1236,173+i*50,1536,173+i*50),fill='#283c51')
    label(1240,190,'+Z ↑',15,dim)
    label(1528,455,'+X →',15,dim,False,'rm')
    label(1230,503,'白圈为起点，实心点为最后有效位置',17,dim)
    draw.line((1230,534,1546,534),fill='#35495e')
    label(1230,568,'可用深度点' if online else '候选点数',19,dim)
    label(1230,631,'内点比例',19,dim)
    label(1230,694,'平均灰度残差',19,dim)
    label(30,775,'画面中的青色点为梯度选点示意',20,mint)
    label(1570,775,('估算内参' if estimate else '参考内参')+(' · 单目相对尺度' if online else ' · 固定深度 · 轨迹无真实距离尺度'),20,dim,False,'rm')
    label(30,837,'跟踪进度',20,fg,True)
    draw.rounded_rectangle((158,831,1300,843),6,fill='#304157')
    xz=poses[:,[1,3]]*np.array([1,-1])
    path=np.rint((xz-(xz.min(0)+xz.max(0))/2)*252/max(1e-9,np.ptp(xz,axis=0).max())+[1386,323]).astype(int).tolist()
    if panels is not None:
        for first in sorted({item[0] for item in panels.values()}):
            indices=[j for j,item in panels.items() if item[0]==first]
            segment=xz[indices]
            center=(segment.min(0)+segment.max(0))/2
            scale=252/max(1e-9,np.ptp(segment,axis=0).max())
            path[first:indices[-1]+1]=np.rint((segment-center)*scale+[1386,323]).astype(int).tolist()
    grid=base.crop((1236,173,1537,474))
    if panels is not None:
        draw.rounded_rectangle((908,88,1190,735),16,fill=panel)
        label(922,122,'关键帧最终深度' if online else '关键帧相对深度',21,fg,True)
        label(922,397,'分段点云 · 最终' if online else '分段点云 · 离线',21,fg,True)
        label(595,775,'转向前后分别建图 · 轨迹独立缩放',18,dim)
    trail=ImageDraw.Draw(base)
    tmp=root/'rendering.mp4'
    out=sp.Popen([encoder,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x900','-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','4','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=sp.PIPE)
    try:
        for i,row in enumerate(rows):
            ok,im=cap.read()
            if not ok: raise ValueError('视频提前结束')
            gray=cv.resize(cv.cvtColor(im,cv.COLOR_BGR2GRAY),size,interpolation=cv.INTER_AREA)
            gray=cv.remap(gray,*maps,cv.INTER_LINEAR)
            color=cv.remap(cv.resize(im,size,interpolation=cv.INTER_AREA),*maps,cv.INTER_LINEAR)
            color=cv.resize(color,(width,648),interpolation=cv.INTER_CUBIC)
            state=row['state']
            accent=red if state=='LOST' else '#ffcb66' if state=='FLOW' else mint
            for x,y in markers(gray,648/size[1]):
                cv.circle(color,(int(x),int(y)),2,(198,250,45),-1,cv.LINE_AA)
            start=0
            if panels is not None:
                if i in panels:
                    start,t,depth,cloud,count=panels[i]
                    if i==start:
                        base.paste(grid,(1236,173))
                else:
                    base.paste(grid,(1236,173))
            page=base.copy()
            page.paste(Image.fromarray(cv.cvtColor(color,cv.COLOR_BGR2RGB)),(30 if panels is not None else 30+(1152-width)//2,88))
            draw=ImageDraw.Draw(page)
            label(1230,46,{'INIT':'初始化','MAP':'深度反馈','TRACK':'帧间直接法' if online else '直接法','FLOW':'光流辅助','LOST':'跟踪丢失'}[state],23,accent,True)
            label(1570,47,f'{i+1:03d} / {n}',20,dim,False,'rm')
            visible=panels is None or i in panels
            if panels is not None:
                if visible:
                    page.paste(depth,(917,151))
                    page.paste(cloud,(917,431))
                    label(922,367,f'关键帧时间  {t:.2f} s',16,dim)
                    label(922,691,f'{count:,} 个收敛点',20,mint,True)
                else:
                    label(1049,262,'快速转向',21,red,True,'mm')
                    label(1049,530,'此区间未建图',18,dim,False,'mm')
                    label(1386,323,'轨迹分段',19,red,True,'mm')
            if visible and i>start and state!='LOST':
                trail.line([tuple(path[i-1]),tuple(path[i])],fill=mint,width=3)
                page.paste(base.crop((1236,173,1537,474)),(1236,173))
            for j,rad,c in ([(start,8,None),(i,5,accent)] if visible else []):
                x,y=path[j]
                draw.ellipse((x-rad,y-rad,x+rad,y+rad),fill=c,outline=fg if not j else c,width=2)
            values=[row.get('available',row['pixels']),f"{float(row['inlier_ratio']):.1%}",f"{float(row['mean_abs_error']):.2f}" if row["mean_abs_error"] else "—"]
            for j,s in enumerate(values):
                label(1546,568+63*j,s if i and state!='LOST' else '—',26,accent if j==1 else fg,True,'rm')
            draw.line((158,837,158+1142*(i+1)/n,837),fill=mint,width=10)
            if state=='LOST':
                draw.line((158+1142*i/n,837,158+1142*(i+1)/n,837),fill=red,width=10)
            label(1570,837,f'{(i+1)/fps:05.2f} s   /   {n/fps:.2f} s',21,fg,False,'rm')
            if i==n//3:page.save(root/'demo_preview.jpg',quality=91)
            out.stdin.write(page.tobytes())
        if cap.read()[0]: raise ValueError("跟踪程序提前结束，视频还有剩余帧")
    finally:
        cap.release()
        out.stdin.close()
        code=out.wait()
    if code: raise ValueError("FFmpeg 编码失败")
    dest=root/(root.name+'_demo.mp4')
    tmp.replace(dest)
    print(dest.resolve())


if __name__=="__main__":
    raise SystemExit(main())
