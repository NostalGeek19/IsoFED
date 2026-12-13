import pygame
import numpy as np
import time
import struct

class Tinted:
    def __init__(self, surface, color):
        self.surface, self.color = surface, color
    def get_rect(self, **kwargs):
        return self.surface.get_rect(**kwargs)

class WorldGPU:
    def __init__(self, size):
        import moderngl as gl
        self.gl = gl
        self.ctx = gl.create_context(require=330)
        self.size = size
        self.atlas_size = min(4096, self.ctx.info['GL_MAX_TEXTURE_SIZE'])
        self.atlas = self.ctx.texture((self.atlas_size, self.atlas_size), 4)
        self.atlas.filter = (gl.NEAREST, gl.NEAREST)
        self.atlas.repeat_x = self.atlas.repeat_y = False
        self.program = self.ctx.program(vertex_shader='''#version 330
            in vec2 pos; in vec2 uv; in vec4 tint;
            out vec2 v_uv; out vec4 v_tint; uniform vec2 size;
            void main(){gl_Position=vec4(pos.x/size.x*2.-1.,1.-pos.y/size.y*2.,0.,1.);v_uv=uv;v_tint=tint;}
        ''', fragment_shader='''#version 330
            uniform sampler2D atlas; uniform vec4 edges[4]; uniform int edge_count; uniform vec2 size; in vec2 v_uv; in vec4 v_tint; out vec4 color;
            void main(){vec2 p=vec2(gl_FragCoord.x,size.y-gl_FragCoord.y); for(int i=0;i<edge_count;i++){if(dot(edges[i].xy,p)+edges[i].z<0.) discard;} color=texture(atlas,v_uv)*v_tint;}
        ''')
        self.program['size'].value = size
        self.program['atlas'].value = 0
        self.program['edge_count'].value = 0
        self.buffer = self.ctx.buffer(reserve=32*6*4096, dynamic=True)
        self.vao = self.ctx.vertex_array(self.program, [(self.buffer,'2f 2f 4f','pos','uv','tint')])
        self.vertices = bytearray(32*6*4096)
        self.vertex_count = 0
        self._pack_vertex = struct.Struct("=8f").pack_into
        self.cache = {}
        self.white = pygame.Surface((1,1), pygame.SRCALPHA); self.white.fill((255,255,255,255))
        self._reset_atlas()
        self.renderer = self.ctx.info.get('GL_RENDERER','unknown')
        self.uploads = self.draws = 0
    def _reset_atlas(self):
        self.cache.clear(); self.x = self.y = self.row_h = 0
    def get_size(self): return self.size
    def get_width(self): return self.size[0]
    def get_height(self): return self.size[1]
    def invalidate(self, surf):
        self.cache.pop(id(surf), None)
    def _region(self, surf):
        key = id(surf)
        if key in self.cache: return self.cache[key][1]
        w,h = surf.get_size(); a = self.atlas_size
        if w>a or h>a: raise ValueError('Sprite exceeds GPU atlas')
        if self.x+w>a: self.x=0; self.y+=self.row_h; self.row_h=0
        if self.y+h>a: self.flush(); self._reset_atlas()
        x,y=self.x,self.y
        self.atlas.write(pygame.image.tobytes(surf,'RGBA'), viewport=(x,y,w,h), alignment=1)
        self.uploads+=1; self.x+=w; self.row_h=max(self.row_h,h)
        uv=(x/a,y/a,(x+w)/a,(y+h)/a)
        self.cache[key]=(surf,uv)
        return uv
    def _emit(self, points, uv, color):
        if self.vertex_count + len(points) > 6*4096: self.flush()
        for p,t in zip(points,uv):
            self._pack_vertex(self.vertices, self.vertex_count*32, *p, *t, *color)
            self.vertex_count += 1
    def blit(self, source, dest):
        tint=(255,255,255)
        if isinstance(source,Tinted): source,tint=source.surface,source.color
        w,h=source.get_size()
        if not w or not h: return pygame.Rect(0,0,0,0)
        x,y=int(dest[0]),int(dest[1]); u,v,U,V=self._region(source)
        alpha=source.get_alpha(); alpha=255 if alpha is None else alpha
        self._emit([(x,y),(x+w,y),(x+w,y+h),(x,y),(x+w,y+h),(x,y+h)],[(u,v),(U,v),(U,V),(u,v),(U,V),(u,V)],tuple(c/255 for c in (*tint,alpha)))
        return pygame.Rect(x,y,w,h)
    def polygon(self,color,points,width=0):
        if width:
            self._raster('polygon',color,points,width); return
        u,v,U,V=self._region(self.white); uv=((u+U)/2,(v+V)/2)
        rgba=tuple(color) if len(color)==4 else (*color,255)
        for i in range(1,len(points)-1):
            self._emit([points[0],points[i],points[i+1]],[uv]*3,tuple(c/255 for c in rgba))
    def _raster(self,kind,color,points,width=0):
        xs,ys=zip(*points); x,y=int(min(xs))-width-2,int(min(ys))-width-2
        w,h=int(max(xs))-x+width+3,int(max(ys))-y+width+3
        surf=pygame.Surface((max(1,w),max(1,h)),pygame.SRCALPHA)
        pygame.draw.polygon(surf,color,[(int(px)-x,int(py)-y) for px,py in points],width)
        self.blit(surf,(x,y))
    def ellipse(self,color,rect,width=0):
        rect=pygame.Rect(rect); surf=pygame.Surface((max(1,rect.w),max(1,rect.h)),pygame.SRCALPHA)
        pygame.draw.ellipse(surf,color,surf.get_rect(),width); self.blit(surf,rect)
    def circle(self,color,center,radius,width=0):
        r=int(radius); surf=pygame.Surface((2*r+2,2*r+2),pygame.SRCALPHA)
        pygame.draw.circle(surf,color,(r,r),r,width); self.blit(surf,(int(center[0])-r,int(center[1])-r))
    def flush(self):
        if not self.vertex_count: return
        self.buffer.write(memoryview(self.vertices)[:self.vertex_count*32]); self.atlas.use(0)
        self.vao.render(self.gl.TRIANGLES,vertices=self.vertex_count); self.vertex_count = 0; self.draws+=1
import math
class DirectGPU(WorldGPU):
    def __init__(self,size):
        super().__init__(size)
        self.clip=pygame.Rect((0,0),size)
        self.mode=0
        self.large={}
    def begin(self,color):
        self.vertex_count = 0; self.uploads=self.draws=0
        self.ctx.screen.use(); self.ctx.viewport=(0,0,*self.size)
        self.ctx.scissor=None; self.clip=self.get_rect()
        self.ctx.enable_only(self.gl.BLEND); self.mode=-1; self._blend(0)
        self.ctx.screen.clear(*(c/255 for c in color[:3]),1)
    def get_rect(self,**kw):
        r=pygame.Rect((0,0),self.size)
        for k,v in kw.items(): setattr(r,k,v)
        return r
    def get_clip(self): return self.clip.copy()
    def set_clip(self,rect=None):
        self.flush(); self.clip=self.get_rect() if rect is None else self.get_rect().clip(rect)
        r=self.clip; self.ctx.scissor=(r.x,self.size[1]-r.bottom,r.w,r.h)
    def set_polygon_clip(self, points=None):
        self.flush()
        if not points:
            self.program['edge_count'].value = 0
            return
        cx = sum(p[0] for p in points) / len(points)
        cy = sum(p[1] for p in points) / len(points)
        edges = []
        for a, b in zip(points, points[1:] + points[:1]):
            nx, ny = a[1]-b[1], b[0]-a[0]
            c = -nx*a[0]-ny*a[1]
            if nx*cx+ny*cy+c < 0:
                nx, ny, c = -nx, -ny, -c
            edges.append((nx, ny, c, 0.0))
        self.program['edges'].value = tuple(edges + [(0.,0.,0.,0.)]*(4-len(edges)))
        self.program['edge_count'].value = len(edges)

    def _blend(self,mode):
        if mode==self.mode:return
        self.flush(); self.mode=mode
        self.ctx.blend_func=(self.gl.ONE,self.gl.ONE) if mode else (self.gl.SRC_ALPHA,self.gl.ONE_MINUS_SRC_ALPHA)
    def fill(self,color,rect=None):
        if rect is None: self.begin(color); return self.get_rect()
        return self.rect(color,rect)
    def blit(self,source,dest,area=None,special_flags=0):
        self._blend(special_flags in (pygame.BLEND_RGBA_ADD,pygame.BLEND_RGB_ADD))
        raw=source.surface if isinstance(source,Tinted) else source
        w,h=raw.get_size()
        if not w or not h:return pygame.Rect(0,0,0,0)
        if area is not None: source=raw.subsurface(area).copy(); raw=source; w,h=raw.get_size()
        if w*h>=262144 or w>self.atlas_size or h>self.atlas_size:
            self.flush(); key=(w,h); tex=self.large.get(key)
            if tex is None:
                tex=self.ctx.texture(key,4); tex.filter=(self.gl.NEAREST,self.gl.NEAREST); self.large[key]=tex
            tex.write(pygame.image.tobytes(raw,'RGBA')); self.uploads+=1
            x,y=dest[0],dest[1]; a=raw.get_alpha(); a=255 if a is None else a
            tint=source.color if isinstance(source,Tinted) else (255,255,255)
            self._emit([(x,y),(x+w,y),(x+w,y+h),(x,y),(x+w,y+h),(x,y+h)],[(0,0),(1,0),(1,1),(0,0),(1,1),(0,1)],tuple(c/255 for c in (*tint,a)))
            self.buffer.write(memoryview(self.vertices)[:self.vertex_count*32]); tex.use(0); self.vao.render(self.gl.TRIANGLES,vertices=self.vertex_count); self.vertex_count = 0; self.draws+=1
            result=pygame.Rect(x,y,w,h)
        else: result=super().blit(source,dest)
        self._blend(0); return result
    def blit_fluid(self, source, x, bottom, height, tint):

        self._blend(0)
        w, h = source.get_size()
        if not w or not h: return
        r = pygame.Rect(0, 0, w, height)
        r.midbottom = (x, bottom)
        x, y = r.topleft
        u,v,U,V = self._region(source)
        alpha = source.get_alpha()
        self._emit([(x,y),(x+w,y),(x+w,y+height),(x,y),(x+w,y+height),(x,y+height)],
                   [(u,v),(U,v),(U,V),(u,v),(U,V),(u,V)],
                   tuple(c/255 for c in (*tint, 255 if alpha is None else alpha)))

    def polygon(self,color,points,width=0):
        if width:
            for a,b in zip(points, list(points[1:])+[points[0]]): self.line(color,a,b,width)
        else: super().polygon(color,points)
    def line(self,color,a,b,width=1):
        dx=b[0]-a[0]; dy=b[1]-a[1]; length=math.hypot(dx,dy)
        if not length:return
        x=-dy/length*width/2; y=dx/length*width/2
        self.polygon(color,[(a[0]+x,a[1]+y),(b[0]+x,b[1]+y),(b[0]-x,b[1]-y),(a[0]-x,a[1]-y)])
    def rect(self,color,rect,width=0,**kw):
        r=pygame.Rect(rect); self.polygon(color,[r.topleft,r.topright,r.bottomright,r.bottomleft],width); return r
    def ellipse(self,color,rect,width=0):
        r=pygame.Rect(rect); n=max(12,min(64,int(max(r.w,r.h)/2)))
        pts=[(r.centerx+r.w/2*math.cos(i*math.tau/n),r.centery+r.h/2*math.sin(i*math.tau/n)) for i in range(n)]
        self.polygon(color,pts,width)
    def circle(self,color,center,radius,width=0):
        x,y=center; self.ellipse(color,(x-radius,y-radius,2*radius,2*radius),width)
    def present(self,*args):
        start=time.perf_counter(); self.flush(); return (time.perf_counter()-start)*1000

def rect(screen,*a,**k): return screen.rect(*a,**k) if isinstance(screen,DirectGPU) else pygame.draw.rect(screen,*a,**k)
def line(screen,*a,**k): return screen.line(*a,**k) if isinstance(screen,DirectGPU) else pygame.draw.line(screen,*a,**k)

def polygon(screen,*a,**k): return screen.polygon(*a,**k) if isinstance(screen,DirectGPU) else pygame.draw.polygon(screen,*a,**k)
def circle(screen,*a,**k): return screen.circle(*a,**k) if isinstance(screen,DirectGPU) else pygame.draw.circle(screen,*a,**k)
