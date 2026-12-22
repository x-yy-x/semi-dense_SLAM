"""Run after tracking with the 640x480 cropped camera model, from repository root."""
from pathlib import Path
import csv
import subprocess
import cv2 as cv
import numpy as np

root = Path('results/phone/corridor')
video = Path('data/phone/corridor.mp4')
camera = root/'crop.yaml'
mapper = Path('build/src/mapping/Release/map_from_poses.exe')


def build_maps(folder, rows, poses):
    # Never match across tracking gaps. Skip short fragments during the turn.
    good = np.flatnonzero([r['state'] != 'LOST' for r in rows])
    runs = np.split(good, np.flatnonzero(np.diff(good)>1)+1)
    folder.mkdir()
    config = folder/'mapping.yaml'
    config.write_text(Path('config/mapping.yaml').read_text(encoding='utf8')
                      .replace('convergence_sigma: 0.01','convergence_sigma: 0.05')
                      .replace('keyframe_translation_ratio: 0.1','keyframe_translation_ratio: 0.2'),encoding='utf8')
    for run in runs:
        if len(run)<30:
            continue
        part = folder/str(run[0])
        part.mkdir()
        cap = cv.VideoCapture(str(video))
        cap.set(cv.CAP_PROP_POS_FRAMES,int(run[0]))
        sample = run[::4]
        with (part/'rgb.txt').open('w') as index:
            for i in run:
                if not cap.grab():
                    raise ValueError('视频提前结束')
                if (i-run[0])%4:
                    continue
                gray = cv.cvtColor(cap.retrieve()[1],cv.COLOR_BGR2GRAY)
                if not cv.imwrite(str(part/f'{i}.png'),cv.resize(gray,(640,480),interpolation=cv.INTER_AREA)):
                    raise OSError('保存建图帧失败')
                print(f'{poses[i,0]:.6f} {i}.png',file=index)
        cap.release()
        np.savetxt(part/'poses.txt',poses[sample],fmt='%.6f')
        subprocess.run([str(mapper),f'--images={part}/rgb.txt',f'--poses={part}/poses.txt',
                        f'--camera={camera}',f'--mapping={config}',f'--output={part}/map',
                        '--display=0','--color-min-depth=0.3','--color-max-depth=3'],check=True)

from PIL import Image


def panels(folder, fps, rows, maps):
    result = {}
    for part in sorted(folder.glob('*/map')):
        start = int(part.parent.name)
        online = 'segment' in rows[0]
        if online:
            end = next((i for i in range(start,len(rows)) if int(rows[i]['segment'])!=start),len(rows))
            if 'element vertex 0' in (part/'map.ply').read_text().splitlines()[:11]:
                continue
        else:
            end = next((i for i in range(start,len(rows)) if rows[i]['state']=='LOST'),len(rows))
        pts = np.loadtxt(part/'map.ply',skiprows=11,ndmin=2)
        assert np.isfinite(pts).all()
        # Oblique projection of this segment's final cloud, clipping distant outliers.
        uv = pts[:,:2] + pts[:,2:3]*[-.45,-.23]
        lo,hi = np.percentile(uv,[1,99],axis=0)
        xy = np.rint((uv-(lo+hi)/2)*min(246/(hi[0]-lo[0]),200/(hi[1]-lo[1]))+[132,111]).astype(int)
        cloud = np.zeros((222,264,3),np.uint8)
        for point,color in zip(xy,pts[:,3:]):
            cv.circle(cloud,tuple(point),1,tuple(color),-1,cv.LINE_AA)
        frames = []
        for file in part.glob('keyframe_*.yml.gz'):
            f = cv.FileStorage(str(file),cv.FILE_STORAGE_READ)
            t = f.getNode('timestamp').real()
            valid = f.getNode('valid').mat()==1
            rho = f.getNode('rho').mat()
            if online:
                im = f.getNode('gray').mat()
            f.release()
            y,x = np.where(valid & (rho>0))
            if not len(x):
                continue
            z = 1/rho[y,x]
            colors = cv.applyColorMap(np.clip((z-.3)*255/2.7,0,255).astype('uint8'),cv.COLORMAP_TURBO)
            if not online:
                im = cv.imread(str(part.parent/f'{round(t*fps)}.png'),0)
                im = cv.remap(im,*maps,cv.INTER_LINEAR)
            im = cv.cvtColor(cv.resize(im,(264,198))//2,cv.COLOR_GRAY2RGB)
            for a,b,c in zip(x,y,colors.reshape(-1,3)[:,::-1]):
                cv.circle(im,(round(a*264/640),round(b*198/480)),2,tuple(map(int,c)),-1,cv.LINE_AA)
            frames.append((t,Image.fromarray(im)))
        cloud = Image.fromarray(cloud)
        for i in range(start,end):
            t,depth = min(frames,key=lambda item:abs(i/fps-item[0]))
            result[i] = (start,t,depth,cloud,len(pts))
    return result


if __name__ == '__main__':
    import shutil
    import sys
    from phone_demo import render, APP
    online = '--online' in sys.argv
    if online:
        root = root.parent/'online'
        camera = root/'crop.yaml'
    root.mkdir(parents=True,exist_ok=True)
    cap = cv.VideoCapture(str(video))
    fps = cap.get(5)
    size = (640,480)
    # Centered 16:9 recording, then a centered manual 4:3 crop.
    f = cv.FileStorage('config/camera_phone_photo.yaml',0)
    K = f.getNode('camera_matrix').mat()
    D = f.getNode('distortion_coefficients').mat()
    f.release()
    K[:2,2] -= [512,384]
    K[:2] *= 640/3072
    R = cv.getOptimalNewCameraMatrix(K,D,size,0,size)[0]
    maps = cv.initUndistortRectifyMap(K,D,None,R,size,cv.CV_16SC2)
    folder = root/'segments'
    if '--render-only' not in sys.argv:
        if folder.exists():
            raise FileExistsError('请先将已有 segments 目录改名备份，或使用 --render-only')
        f = cv.FileStorage(str(camera),cv.FILE_STORAGE_WRITE)
        for k,v in zip(('image_width','image_height','camera_matrix','distortion_coefficients'),(*size,K,D)):
            f.write(k,v)
        f.release()
        subprocess.run([str(APP),'--source=video',f'--path={video}',f'--camera={camera}',
                        f'--output={root}','--display=0',f'--online={int(online)}'],check=True)
    with (root/'tracking.csv').open() as log:
        rows = list(csv.DictReader(log))
    poses = np.loadtxt(root/'traj.txt')
    if not online and '--render-only' not in sys.argv:
        build_maps(folder,rows,poses)
    render(root,cap,rows,poses,maps,size,fps,shutil.which('ffmpeg'),True,panels(folder,fps,rows,maps))
