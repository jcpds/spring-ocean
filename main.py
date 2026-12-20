"""Spring Ocean: large 3D vector lattice, continuous spiral pins, diagnostics."""
import os
# Set before importing Numba. Tune with NUMBA_NUM_THREADS=8, 12, or 20.
os.environ.setdefault("NUMBA_NUM_THREADS", "12")
import numpy as np
from numba import njit, prange, get_num_threads
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

DT = 0.018
STEPS_PER_FRAME = 10


@njit(inline="always")
def _bond_force(delta, k, scale, mode):
    # 0 linear, 1 softening, 2 hardening; all derive from bond potentials.
    if mode == 0:
        return k * delta
    r = delta / scale
    root = np.sqrt(1.0 + r*r)
    if mode == 1:
        return k * delta / root
    return k * delta * root


@njit(inline="always")
def _bond_potential(delta, k, scale, mode):
    if mode == 0:
        return 0.5 * k * delta * delta
    r = delta / scale
    root = np.sqrt(1.0 + r*r)
    if mode == 1:
        return k * delta * delta / (root + 1.0)
    # Algebraically stable form of K*scale^2/3 * ((1+r^2)^1.5 - 1).
    return (k * delta * delta / 3.0) * (root + 1.0/(root + 1.0))


@njit(inline="always")
def _tangent_stiffness(delta, k, scale, mode):
    if mode == 0:
        return k
    r = delta / scale
    root = np.sqrt(1.0 + r*r)
    if mode == 1:
        return k / (root*root*root)
    return k * (1.0 + 2.0*r*r) / root


@njit(parallel=True, cache=True)
def _half_kick(u, v, dt, k, mass, soft_scale, mode):
    n = u.shape[1]
    coeff = 0.5 * dt / mass
    for x in prange(1, n - 1):
        for y in range(1, n - 1):
            for z in range(1, n - 1):
                for q in range(3):
                    center = u[q, x, y, z]
                    force = (
                        _bond_force(u[q, x+1, y, z]-center, k, soft_scale, mode)
                        + _bond_force(u[q, x-1, y, z]-center, k, soft_scale, mode)
                        + _bond_force(u[q, x, y+1, z]-center, k, soft_scale, mode)
                        + _bond_force(u[q, x, y-1, z]-center, k, soft_scale, mode)
                        + _bond_force(u[q, x, y, z+1]-center, k, soft_scale, mode)
                        + _bond_force(u[q, x, y, z-1]-center, k, soft_scale, mode)
                    )
                    v[q, x, y, z] += coeff * force

@njit(parallel=True, cache=True)
def _damp_and_drift(u, v, damping, dt, mass):
    n = u.shape[1]
    lost_by_x = np.zeros(n, dtype=np.float64)
    for x in prange(1, n - 1):
        loss = 0.0
        for y in range(1, n - 1):
            for z in range(1, n - 1):
                decay = damping[x, y, z]
                for q in range(3):
                    old = v[q, x, y, z]
                    new = old * decay
                    loss += 0.5 * mass * (old*old - new*new)
                    v[q, x, y, z] = new
                    u[q, x, y, z] += dt * new
        lost_by_x[x] = loss
    return np.sum(lost_by_x)

@njit(parallel=True, cache=True)
def _energy(u, v, mass, tension, soft_scale, mode):
    n = u.shape[1]
    by_x = np.zeros((n, 2), dtype=np.float64)
    for x in prange(n):
        kinetic = 0.0
        potential = 0.0
        for y in range(n):
            for z in range(n):
                for q in range(3):
                    vv = v[q,x,y,z]
                    kinetic += vv*vv
                    here = u[q,x,y,z]
                    if x < n-1:
                        potential += _bond_potential(here-u[q,x+1,y,z], tension, soft_scale, mode)
                    if y < n-1:
                        potential += _bond_potential(here-u[q,x,y+1,z], tension, soft_scale, mode)
                    if z < n-1:
                        potential += _bond_potential(here-u[q,x,y,z+1], tension, soft_scale, mode)
        by_x[x,0] = kinetic
        by_x[x,1] = potential
    return 0.5*mass*np.sum(by_x[:,0]), np.sum(by_x[:,1])

@njit(parallel=True, cache=True)
def _central_kinetic(v, mass, half_width):
    n=v.shape[1];c=n//2
    accum=np.zeros(2*half_width+1,dtype=np.float64)
    for ix in prange(2*half_width+1):
        x=c-half_width+ix
        if x < 0 or x >= n:continue
        partial=0.0
        for y in range(max(0,c-half_width),min(n,c+half_width+1)):
            for z in range(max(0,c-half_width),min(n,c+half_width+1)):
                for q in range(3):
                    vv=v[q,x,y,z];partial+=vv*vv
        accum[ix]=partial
    return 0.5*mass*np.sum(accum)

@njit(parallel=True, cache=True)
def _regional_energy(u, v, mass, tension, soft_scale, mode, radius):
    n=u.shape[1]; c=n//2
    accum=np.zeros(n,dtype=np.float64)
    for x in prange(max(1,c-radius), min(n-1,c+radius+1)):
        subtotal=0.0
        for y in range(max(1,c-radius), min(n-1,c+radius+1)):
            for z in range(max(1,c-radius), min(n-1,c+radius+1)):
                if (x-c)**2+(y-c)**2+(z-c)**2>radius*radius:continue
                for q in range(3):
                    vv=v[q,x,y,z]
                    subtotal+=0.5*mass*vv*vv
                    center=u[q,x,y,z]
                    # Half of each of six adjacent bonds belongs to this node.
                    subtotal+=0.5*(_bond_potential(center-u[q,x+1,y,z],tension,soft_scale,mode)
                                  +_bond_potential(center-u[q,x-1,y,z],tension,soft_scale,mode)
                                  +_bond_potential(center-u[q,x,y+1,z],tension,soft_scale,mode)
                                  +_bond_potential(center-u[q,x,y-1,z],tension,soft_scale,mode)
                                  +_bond_potential(center-u[q,x,y,z+1],tension,soft_scale,mode)
                                  +_bond_potential(center-u[q,x,y,z-1],tension,soft_scale,mode))
        accum[x]=subtotal
    return np.sum(accum)

class Ocean:
    def __init__(self, n=97, backend=None):
        self.n = n
        self.u = np.zeros((3,n,n,n), np.float32)
        self.v = np.zeros_like(self.u)
        self.k = 1.0
        self.m = 1.0
        self.soft_scale = 2.0
        self.mode = 1
        self.initial_energy = 0.0
        self.t = 0.0
        self.absorbed = 0.0
        self.sponge = max(10, int(n * .13))
        d = np.minimum(np.arange(n), n-1-np.arange(n))
        distance = np.minimum(np.minimum(d[:,None,None],d[None,:,None]),d[None,None,:])
        gamma = 3.0*np.clip((self.sponge-distance)/self.sponge,0,1)**3
        self.damping = np.exp(-gamma.astype(np.float32)*DT)
        self.gpu = None
        backend = backend or os.environ.get("SPRING_BACKEND", "auto")
        if backend not in ("cpu", "gpu", "auto"):
            raise ValueError("SPRING_BACKEND must be cpu, gpu or auto")
        if backend != "cpu":
            try:
                from gpu import Solver
                self.gpu = Solver(self)
            except Exception as exc:
                if backend == "gpu":
                    raise
                print(f"GPU unavailable ({exc}), using CPU")
        self.device = self.gpu.name if self.gpu else f"CPU ({get_num_threads()} threads)"
        print("Solver:", self.device)

    def reset(self):
        self.u.fill(0); self.v.fill(0); self.t=0.; self.absorbed=0.; self.initial_energy=0.
    def step(self, count=1):
        if self.gpu:
            self.gpu.advance(self, DT, count)
            self.t += count * DT
        else:
            for _ in range(count):
                self._cpu_step()

    def _cpu_step(self):
        # Two parallel force evaluations plus one fused parallel damping/drift.
        # Fixed boundary cells remain zero because kernels update interior only.
        _half_kick(self.u, self.v, DT, self.k, self.m, self.soft_scale, self.mode)
        self.absorbed += max(0.0, _damp_and_drift(self.u, self.v, self.damping, DT, self.m))
        _half_kick(self.u, self.v, DT, self.k, self.m, self.soft_scale, self.mode)
        self.t += DT
    def kick(self, xyz, axis, amount, width=1.3):
        n=self.n; x,y,z=xyz
        radius=int(np.ceil(3*width))
        sx=slice(max(1,x-radius),min(n-1,x+radius+1))
        sy=slice(max(1,y-radius),min(n-1,y+radius+1))
        sz=slice(max(1,z-radius),min(n-1,z+radius+1))
        xx,yy,zz=np.ogrid[sx,sy,sz]
        g=np.exp(-((xx-x)**2+(yy-y)**2+(zz-z)**2)/(2*width**2))
        self.v[axis,sx,sy,sz] += np.float32(amount)*g.astype(np.float32)
    def rotor(self,xyz,amount,plane=0,phase=0.0):
        # Quadrature motion in XY/XZ/YZ; phase rotates the initial state.
        n=self.n;x,y,z=xyz; r=3
        sx=slice(max(1,x-r),min(n-1,x+r+1));sy=slice(max(1,y-r),min(n-1,y+r+1));sz=slice(max(1,z-r),min(n-1,z+r+1))
        xx,yy,zz=np.ogrid[sx,sy,sz]
        g=np.exp(-((xx-x)**2+(yy-y)**2+(zz-z)**2)/3.4).astype(np.float32)
        axes=((0,1),(0,2),(1,2))[plane]
        self.u[axes[0],sx,sy,sz] += amount*np.cos(phase)*g
        self.u[axes[1],sx,sy,sz] += amount*np.sin(phase)*g
        self.v[axes[0],sx,sy,sz] += -amount*np.sin(phase)*g
        self.v[axes[1],sx,sy,sz] += amount*np.cos(phase)*g
    def energy(self):
        return _energy(self.u, self.v, self.m, self.k, self.soft_scale, self.mode)
    def regional_energy(self, radius=16):
        return _regional_energy(self.u,self.v,self.m,self.k,self.soft_scale,self.mode,radius)
    def central_energy(self, half_width=16):
        return _central_kinetic(self.v, self.m, half_width)

def spiral_points(n,plane,turns=3.4,count=45):
    """Logarithmic Fibonacci spiral: radius grows by phi each quarter turn.
    Sample equal distances along the single continuous curve, not sunflower dots.
    """
    c=n//2
    theta=np.linspace(0,turns*2*np.pi,6000)
    phi=(1+np.sqrt(5))/2
    growth=np.exp(np.log(phi)*theta/(np.pi/2))
    r=2+(.27*n-2)*(growth-1)/(growth[-1]-1)
    a=r*np.cos(theta); b=r*np.sin(theta)
    arc=np.r_[0,np.cumsum(np.hypot(np.diff(a),np.diff(b)))]
    ss=np.linspace(0,arc[-1],count)
    xs=np.interp(ss,arc,a);ys=np.interp(ss,arc,b)
    pts=[];seen=set()
    for dx,dy in zip(xs,ys):
        x=int(round(c+dx));y=int(round(c+dy))
        xyz=((x,y,c),(x,c,y),(c,x,y))[plane]
        if xyz not in seen and all(2<=v<n-2 for v in xyz):
            pts.append(xyz);seen.add(xyz)
    return pts

def conical_spiral(n,count=85,turns=5):
    c=n//2;pts=[];seen=set()
    # An actual 3D curve: widening radius as height increases, like a shell/cone.
    for q in np.linspace(0,1,count*4):
        angle=2*np.pi*turns*q
        r=1.5+(.23*n)*q
        xyz=(int(round(c+r*np.cos(angle))),int(round(c+r*np.sin(angle))),int(round(c+.32*n*(q-.5))))
        if xyz not in seen and all(2<=v<n-2 for v in xyz):
            pts.append(xyz);seen.add(xyz)
        if len(pts)>=count:break
    return pts

def profile_pins(n):
    """Fibonacci-sphere sampling of signed radial wavelets in 3D.
    Designed to bias a central strong packet and weak exterior halo, not to
    prescribe the target waveform or guarantee a stationary solution.
    """
    c=n//2; pts=[]
    # Strong core shells, weaker distant halo. A fixed 3D pattern of impulses.
    shells=[(3.0,22,1.),(5.0,34,-.82),(7.0,42,.66),(9.0,48,-.42),
            (13.0,54,.15),(19.0,62,-.055),(25.0,68,.018)]
    golden=np.pi*(3-np.sqrt(5))
    for radius,num,amp in shells:
        for i in range(num):
            z=1-2*(i+.5)/num
            rr=np.sqrt(max(0.,1-z*z))
            theta=i*golden
            xyz=tuple(int(round(v)) for v in (c+radius*rr*np.cos(theta),c+radius*rr*np.sin(theta),c+radius*z))
            if all(2<=v<n-2 for v in xyz):pts.append((xyz,amp))
    return pts

def spherical_array(n, count=96, radius_frac=.20):
    """Fibonacci sphere of emitters; all coordinates inside the absorbing layer."""
    c=n//2;radius=max(5,int(n*radius_frac)); golden=np.pi*(3-np.sqrt(5))
    pts=[];seen=set()
    for i in range(count):
        zz=1-2*(i+.5)/count
        rr=np.sqrt(max(0.,1-zz*zz));a=i*golden
        xyz=tuple(int(round(v)) for v in (c+radius*rr*np.cos(a),c+radius*rr*np.sin(a),c+radius*zz))
        if xyz not in seen and all(2<=v<n-2 for v in xyz):pts.append(xyz);seen.add(xyz)
    return pts

def make_preset(name,n,amp,delay,phase_deg=90.0):
    events=[];pts=[]
    if name.startswith('Spiral') or name.startswith('Alternating'):
        planes=int(name[-1]);alt=name.startswith('Alternating')
        for plane in range(planes):
            for i,xyz in enumerate(spiral_points(n,plane)):
                events.append((0.,xyz,(2,1,0)[plane],amp*(-1 if alt and i%2 else 1),'kick'))
                pts.append(xyz)
    elif name.startswith('Timed circle'):
        planes=int(name[-1]);c=n//2
        for plane in range(planes):
            for i in range(24):
                a=2*np.pi*i/24;r=int(.22*n)
                x=int(round(c+r*np.cos(a)));y=int(round(c+r*np.sin(a)))
                xyz=((x,y,c),(x,c,y),(c,x,y))[plane]
                events.append((i*delay,xyz,(2,1,0)[plane],amp,'kick'));pts.append(xyz)
    elif name=='Rotating spiral':
        pts=spiral_points(n,0)
        for xyz in pts:events.append((0.,xyz,0,amp*.25,'rotor'))
    elif name in ('Dual perpendicular rotors','Dual parallel rotors','Three-axis rotors'):
        # Each planar spiral uses quadrature X/Y, X/Z or Y/Z mass motion.
        # Source phase is adjustable; no guarantee of destructive far-field interference.
        phase=np.deg2rad(phase_deg)
        c=n//2
        planes=(0,1) if name=='Dual perpendicular rotors' else ((0,0) if name=='Dual parallel rotors' else (0,1,2))
        for j,plane in enumerate(planes):
            spiral=spiral_points(n,plane)
            for xyz in spiral:
                if name=='Dual parallel rotors':
                    shift=max(2,int(.055*n)) * (-1 if j==0 else 1)
                    xyz=(xyz[0],xyz[1],xyz[2]+shift)
                # phase relative to first plane; 3-axis offsets 0,phase,2*phase
                events.append((0.,xyz,plane,amp*.25,'rotor',j*phase))
                pts.append(xyz)
    elif name=='Spherical phased array':
        # Inward-converging wavelets with an azimuthal phase twist; successive
        # emitters are delayed over a full period. A finite impulse sequence.
        for xyz in spherical_array(n):
            x,y,z=xyz;c=n//2
            theta=np.arctan2(y-c,x-c)
            phase=(theta%(2*np.pi))/(2*np.pi)
            # Four phase bins, so sources do not fire simultaneously.
            stage=int(4*phase)%4
            events.append((stage*delay,xyz,2,amp*.25*(1 if stage<2 else -1),'kick'))
            pts.append(xyz)
    elif name=='Conical 3D spiral':
        pts=conical_spiral(n)
        for i,xyz in enumerate(pts):events.append((0.,xyz,2,amp*(-1 if i%2 else 1),'kick'))
    elif name=='Target-inspired 3D':
        for xyz,weight in profile_pins(n):
            events.append((0.,xyz,2,amp*weight,'kick'));pts.append(xyz)
    return pts,sorted(events,key=lambda x:x[0])

def main():
    plt.style.use('dark_background')
    fig=plt.figure(figsize=(23.9,10),facecolor='#000000')
    try:fig.canvas.manager.set_window_title('Spring Ocean — 3D rotor experiments | 3 stiffness modes')
    except AttributeError:pass
    fig.suptitle('SPRING OCEAN 3D  |  MULTICORE  |  LINEAR / SOFTENING / HARDENING',fontsize=13,y=.995)
    ocean=[Ocean(97)]; pins=[];pending=[];running=[True];base_energy=[None]
    diagnostics=[None];frame=[0]
    # Three large square windows, occupying nearly the entire upper display.
    gs=fig.add_gridspec(1,3,left=.015,right=.985,top=.956,bottom=.365,wspace=.055)
    axs=[fig.add_subplot(gs[0,i]) for i in range(3)]
    for ax,title in zip(axs,['XY slice  (Z depth)','XZ slice  (Y center)','YZ slice  (X center)']):
        ax.set_title(title,fontsize=10,pad=3)
        ax.set_facecolor('black');ax.tick_params(labelsize=7,length=2)
    cmap=LinearSegmentedColormap.from_list('blackwaves',['#438cff','#07182b','#000000','#2a0909','#ff685a'])
    ims=[ax.imshow(np.zeros((97,97)),origin='lower',cmap=cmap,
            norm=TwoSlopeNorm(vmin=-.2,vcenter=0,vmax=.2),interpolation='bilinear') for ax in axs]
    marks=[ax.scatter([],[],marker='+',s=18,c='#ffe082',linewidths=.7) for ax in axs]
    def slider(label,x,y,w,val,lo,hi):
        ax=fig.add_axes([x,y,w,.017],facecolor='#172330')
        return Slider(ax,label,lo,hi,valinit=val,color='#4cb6e1',valfmt='%.2f')
    # Control strip occupies bottom ~30% of window; no overlays on slice panels.
    tension=slider('K',.065,.251,.19,1.,.1,60.)
    mass=slider('m',.065,.212,.19,1.,.25,5.)
    depth=slider('Z',.065,.173,.19,48.,0.,128.)
    amplitude=slider('Impulse',.065,.134,.19,2.5,.1,7.)
    delay=slider('Delay',.065,.095,.19,.4,.05,2.)
    softness=slider('Soft scale',.325,.251,.185,2.,.02,20.)
    phase=slider('Phase deg',.325,.212,.185,90.,0.,360.)
    def radios(x,y,w,h,labels,active=0,fontsize=8):
        ax=fig.add_axes([x,y,w,h],facecolor='#090e17')
        r=RadioButtons(ax,labels,active=active,activecolor='#4eb0e0')
        for lab in r.labels:lab.set_fontsize(fontsize)
        return r
    lattice=radios(.295,.085,.09,.103,['65','97','129'],1)
    component=radios(.412,.068,.105,.125,['X','Y','Z','Magnitude'],2)
    sign=radios(.54,.078,.095,.075,['Push','Pull'])
    mode=radios(.53,.188,.12,.100,['Linear','Softening','Hardening'],1,fontsize=9)
    presets=['Spiral 1','Spiral 2','Spiral 3',
             'Alternating 1','Alternating 2','Alternating 3',
             'Timed circle 1','Timed circle 2','Timed circle 3',
             'Rotating spiral','Dual perpendicular rotors','Dual parallel rotors',
             'Three-axis rotors','Spherical phased array','Conical 3D spiral','Target-inspired 3D']
    preset=radios(.675,.025,.155,.255,presets,fontsize=8)
    def button(label,x,y,w):
        ax=fig.add_axes([x,y,w,.035]);return Button(ax,label,color='#1c2c40',hovercolor='#32516b')
    apply=button('Apply preset',.85,.245,.13)
    pause=button('Pause',.85,.190,.06)
    reset=button('Reset',.92,.190,.06)
    pulse=button('Center',.85,.135,.13)
    status=fig.text(.035,.340,'',fontsize=9,color='#bad5e8')
    wave_info=fig.text(.035,.318,'',fontsize=9,color='#c0d8ee')
    status2=fig.text(.035,.008,'Click a slice to kick the lattice. Presets are freely evolving after injection.',fontsize=8,color='#a9c4d4')
    def reset_all(_=None):
        ocean[0].reset();pins.clear();pending.clear();base_energy[0]=None;diagnostics[0]=None
    def new_lattice(value):
        ocean[0]=Ocean(int(value));pins.clear();pending.clear();base_energy[0]=None;diagnostics[0]=None
        depth.valmax=ocean[0].n-1
        depth.ax.set_xlim(depth.valmin,depth.valmax)
        depth.set_val(ocean[0].n//2)
        for im in ims:
            im.set_data(np.zeros((ocean[0].n,ocean[0].n)))
            im.set_extent((-.5,ocean[0].n-.5,-.5,ocean[0].n-.5))
    lattice.on_clicked(new_lattice)
    def do_apply(_):
        reset_all()
        pins_new,ev=make_preset(preset.value_selected,ocean[0].n,amplitude.val,delay.val,phase.val)
        pins.extend(pins_new);pending.extend(ev)
        if not running[0]:toggle(None)
    def toggle(_):
        running[0]=not running[0]
        pause.label.set_text('Pause' if running[0] else 'Resume')
    def center(_):
        c=ocean[0].n//2; ocean[0].kick((c,c,c),2,amplitude.val);pins.append((c,c,c))
    apply.on_clicked(do_apply);pause.on_clicked(toggle);reset.on_clicked(reset_all);pulse.on_clicked(center)
    def click(event):
        if event.inaxes not in axs or event.xdata is None or event.ydata is None:return
        n=ocean[0].n
        a=int(np.clip(round(event.xdata),1,n-2));b=int(np.clip(round(event.ydata),1,n-2))
        if event.inaxes==axs[0]:xyz=(a,b,int(depth.val))
        elif event.inaxes==axs[1]:xyz=(a,n//2,b)
        else:xyz=(n//2,a,b)
        axis={'X':0,'Y':1,'Z':2,'Magnitude':2}[component.value_selected]
        ocean[0].kick(xyz,axis,amplitude.val*(1 if sign.value_selected=='Push' else -1))
        pins.append(xyz)
    fig.canvas.mpl_connect('button_press_event',click)
    def draw():
        o=ocean[0];o.k=tension.val;o.m=mass.val;o.soft_scale=softness.val;o.mode={"Linear":0,"Softening":1,"Hardening":2}[mode.value_selected]
        if running[0]:
            remaining = STEPS_PER_FRAME
            while remaining:
                while pending and pending[0][0]<=o.t+1e-9:
                    event=pending.pop(0)
                    _,xyz,axis,amount,kind=event[:5]
                    extra=event[5] if len(event)==6 else 0.0
                    if kind=='rotor':o.rotor(xyz,amount,axis,extra)
                    else:o.kick(xyz,axis,amount)
                # Stop before the next scheduled impulse.
                count = remaining
                if pending:
                    count = min(count, max(1, int(np.ceil((pending[0][0]-o.t-1e-9)/DT))))
                o.step(count)
                remaining -= count
            if not pending and base_energy[0] is None:
                base_energy[0]=sum(o.energy())+o.absorbed
        chosen=component.value_selected
        field=np.sqrt(np.sum(o.u*o.u,axis=0)) if chosen=='Magnitude' else o.u[{'X':0,'Y':1,'Z':2}[chosen]]
        z=int(np.clip(round(depth.val),0,o.n-1));c=o.n//2
        slices=(field[:,:,z].T,field[:,c,:].T,field[c,:,:].T)
        peak=max(float(np.max(np.abs(s))) for s in slices)
        scale=max(.005,peak*.8)
        for im,data in zip(ims,slices):
            im.set_data(data)
            im.set_norm(TwoSlopeNorm(vmin=-scale,vcenter=0,vmax=scale))
        pts=([ (x,y) for x,y,pz in pins if abs(pz-z)<=1],
             [ (x,pz) for x,py,pz in pins if abs(py-c)<=1],
             [ (y,pz) for px,y,pz in pins if abs(px-c)<=1])
        for mark,xy in zip(marks,pts):mark.set_offsets(np.asarray(xy,float).reshape(-1,2))
        frame[0]+=1
        # Diagnostic reductions are expensive on large lattices; update every
        # fifth drawn frame, but always after reset/first render.
        if diagnostics[0] is None or frame[0]%5==0:
            ke,pe=o.energy();total=ke+pe
            region=o.regional_energy(min(16,o.n//4))
            coreke=o.central_energy()
            # Full-volume bond strain diagnostic; sampled only when energy updates.
            max_strain = max(float(np.max(np.abs(np.diff(o.u,axis=ax)))) for ax in (1,2,3))
            relative_k = _tangent_stiffness(max_strain, o.k, o.soft_scale, o.mode) / o.k
            diagnostics[0]=(total,region,coreke,max_strain,relative_k)
        total,region,coreke,max_strain,relative_k=diagnostics[0]
        conserved=total+o.absorbed
        ratio='—' if not base_energy[0] else f'{100*conserved/base_energy[0]:.2f}%'
        retention=100*region/total if total>1e-12 else 0.0
        status.set_text(f'{mode.value_selected}  core sphere={retention:.1f}%  L={o.soft_scale:.2f}  N={o.n}  {o.device}  t={o.t:.2f}  E={total:.3g}  absorbed={o.absorbed:.3g}  E+absorbed={conserved:.3g}  check={ratio}  core KE={coreke:.3g}  queued={len(pending)}')
        wave_info.set_text(f'Max bond strain={max_strain:.4g}  |  tangent stiffness at max strain={relative_k*100:.1f}% of K  |  local small-signal speed ratio={np.sqrt(relative_k):.3f}  (relative to unstrained lattice)')
        fig.canvas.draw_idle()
    # Any parameter change changes the Hamiltonian; reset automatically so
    # diagnostic energy comparisons are not silently invalidated.
    for control in (tension, mass, softness):
        control.on_changed(lambda _: reset_all())
    mode.on_clicked(lambda _: reset_all())
    timer=fig.canvas.new_timer(interval=50)
    timer.add_callback(draw);timer.start();draw();plt.show()

if __name__=='__main__':main()
