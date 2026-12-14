import sys; sys.path.insert(0,'src')
import numpy as np, pipeline as P
from orbit import radec
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
f='data/tess-s0019-1-4_82.940000_39.010000_120x80_astrocut.fits'
t,flux,wcs,hdr=P.load_cutout(f); tref=0.5*(t.min()+t.max())
a,e,i,Om,w,M0,ep=np.load('refs/tno2_elements.npy')
p=radec(a,e,i,Om,w,M0,ep,[tref+2457000-1,tref+2457000,tref+2457000+1])
xy=np.array([wcs.world_to_pixel_values(r,d) for r,d,_ in p]); x0,y0=xy[1]; vx,vy=(xy[2]-xy[0])/2
tb,img,sig,pix=P.preprocess(t,flux)
def stackimg(vx,vy):
    acc=np.zeros_like(img[0]); den=np.zeros_like(img[0])
    for k in range(len(tb)):
        dx=int(np.rint(vx*(tb[k]-tref))); dy=int(np.rint(vy*(tb[k]-tref)))
        iv=1/(sig[k]**2*pix**2); iv[~np.isfinite(iv)]=0
        acc+=np.roll(np.roll(img[k]*iv,-dy,0),-dx,1); den+=np.roll(np.roll(iv,-dy,0),-dx,1)
    return np.where(den>0,acc/np.sqrt(den),0)
S=stackimg(vx,vy); mad=1.4826*np.median(np.abs(S-np.median(S)))
yi,xi=int(round(y0)),int(round(x0))
print('pred x0,y0,v',x0,y0,vx,vy,' S/N at pred (raw, MAD-normed):',S[yi,xi], S[yi,xi]/mad)
sub=S[yi-4:yi+5,xi-4:xi+5]/mad; print(np.round(sub,1))
fseg,eseg=P.segment_fluxes(tb,img,sig,pix,x0,y0,vx,vy,tref); print('segments',fseg/eseg)
fig,ax=plt.subplots(1,3,figsize=(15,4))
ax[0].imshow(np.median(flux,0),origin='lower',vmax=np.percentile(np.median(flux,0),99)); ax[0].plot(x0+vx*(tb-tref),y0+vy*(tb-tref),'r-',lw=.5); ax[0].set_title('median frame + TNO-2 track')
ax[1].imshow(S/mad,origin='lower',vmin=-4,vmax=8); ax[1].plot(x0,y0,'r+',ms=20); ax[1].set_title('stack on TNO-2 velocity')
ax[2].imshow(np.log10(pix),origin='lower'); ax[2].set_title('log pixel noise (inf=masked)')
plt.savefig('results/s19_tno2_diag.png',dpi=110,bbox_inches='tight')
