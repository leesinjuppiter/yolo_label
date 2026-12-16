"""Shared checks for manual boundary repair and SAM3 suggestions."""
import cv2
import numpy as np

def simple_ring(p):
    n=len(p)
    if n<3 or len(set(map(tuple,p)))<n:return False
    a=np.asarray(p,dtype=float)
    b=np.roll(a,-1,axis=0)
    lo,hi=np.minimum(a,b),np.maximum(a,b)
    for i in range(n-2):
        js=np.flatnonzero(((hi[i]>=lo[i+2:])&(lo[i]<=hi[i+2:])).all(1))+i+2
        if i==0: js=js[js!=n-1]
        for j in js:
            def side(x,y,z):
                return (y[0]-x[0])*(z[1]-x[1])-(y[1]-x[1])*(z[0]-x[0])
            if side(a[i],b[i],a[j])*side(a[i],b[i],b[j])<=0 and side(a[j],b[j],a[i])*side(a[j],b[j],b[i])<=0:return False
    return True

def outline(binary, pos, neg, epsilon=.75):
    """Prefer the connected component containing the most positive prompts."""
    m=np.ascontiguousarray(binary,dtype=np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(m,connectivity=8)
    if n<2:return None
    def hits(coords):return [int(labels[int(y),int(x)]) for x,y in coords]
    plus,minus=hits(pos),hits(neg)
    k=max(range(1,n),key=lambda j:(plus.count(j),-minus.count(j),int(stats[j,4])))
    if stats[k,4]<15 or (pos and k not in plus):return None
    contour=max(cv2.findContours((labels==k).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea)
    for tol in (epsilon,max(1.,epsilon),max(1.6,epsilon),max(2.5,epsilon)):
        poly=cv2.approxPolyDP(contour,tol,True).reshape(-1,2)
        if 3<=len(poly)<=1400 and cv2.contourArea(poly)>=10 and simple_ring(poly):
            return dict(polygon=poly.tolist(),tolerance=tol,parts=n-1,discarded=int(np.count_nonzero(m)-stats[k,4]),
                        raw_area=int(stats[k,4]),missed=len(pos)-plus.count(k),wrong=minus.count(k))
    return None

