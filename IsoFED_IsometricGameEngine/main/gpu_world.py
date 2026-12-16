import pygame
import numpy as np
import time
import struct
from collections import OrderedDict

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
            uniform sampler2D atlas; uniform vec4 edges[4]; uniform int edge_count; uniform vec2 size;
            uniform int preview_mode; uniform float preview_tile_px;
            uniform vec2 preview_center; uniform float preview_half_chunk;
            in vec2 v_uv; in vec4 v_tint; out vec4 color;
            void main(){
                vec2 p=vec2(gl_FragCoord.x,size.y-gl_FragCoord.y);
                for(int i=0;i<edge_count;i++){if(dot(edges[i].xy,p)+edges[i].z<0.) discard;}
                if(preview_mode!=0){
                    vec2 delta=(p-preview_center)/max(1.0,preview_tile_px);
                    vec2 tile_delta=vec2(delta.x+2.0*delta.y,-delta.x+2.0*delta.y);
                    float dist=length(max(abs(tile_delta)-vec2(preview_half_chunk),vec2(0.0)));
                    float fade=smoothstep(0.0,12.0,dist);
                    vec2 atlas_px=vec2(textureSize(atlas,0));
                    vec2 texel=v_uv*atlas_px-0.5;
                    vec2 f=fract(texel);
                    vec2 sharp=smoothstep(vec2(0.28),vec2(0.72),f);
                    vec2 uv=(floor(texel)+0.5+mix(sharp,f,mix(0.15,0.85,fade)))/atlas_px;
                    color=texture(atlas,uv)*v_tint;
                    color.rgb*=mix(1.0,0.92,fade);
                }else{
                    color=texture(atlas,v_uv)*v_tint;
                }
            }
        ''')
        self.program['size'].value = size
        self.program['atlas'].value = 0
        self.program['edge_count'].value = 0
        self.program['preview_mode'].value = 0
        self.program['preview_tile_px'].value = 1.0
        self.program['preview_center'].value = (0.0, 0.0)
        self.program['preview_half_chunk'].value = 8.0
        self.buffer = self.ctx.buffer(reserve=32*6*4096, dynamic=True)
        self.vao = self.ctx.vertex_array(self.program, [(self.buffer,'2f 2f 4f','pos','uv','tint')])
        self.vertices = bytearray(32*6*4096)
        self.vertex_count = 0
        self._pack_vertex = struct.Struct("=8f").pack_into
        self._pack_quad = struct.Struct("=48f").pack_into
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
    def _quad(self, x, y, w, h, u, v, U, V, color):
        if self.vertex_count + 6 > 6*4096:
            self.flush()
        X, Y = x+w, y+h
        self._pack_quad(self.vertices, self.vertex_count*32,
                        x,y,u,v,*color, X,y,U,v,*color, X,Y,U,V,*color,
                        x,y,u,v,*color, X,Y,U,V,*color, x,Y,u,V,*color)
        self.vertex_count += 6

    def _blit_sprite(self, source, dest, w, h, tint):
        x,y=int(dest[0]),int(dest[1])
        u,v,U,V=self._region(source)
        alpha=source.get_alpha()
        color=(tint[0]/255, tint[1]/255, tint[2]/255, 1.0 if alpha is None else alpha/255)
        self._quad(x,y,w,h,u,v,U,V,color)
        return pygame.Rect(x,y,w,h)

    def blit(self, source, dest):
        tint=(255,255,255)
        if isinstance(source,Tinted): source,tint=source.surface,source.color
        w,h=source.get_size()
        if not w or not h: return pygame.Rect(0,0,0,0)
        return self._blit_sprite(source,dest,w,h,tint)
    def polygon(self,color,points,width=0):
        if width:
            self._raster('polygon',color,points,width); return
        u,v,U,V=self._region(self.white); uv=((u+U)/2,(v+V)/2)
        rgba=tuple(color) if len(color)==4 else (*color,255)
        tint=tuple(c/255 for c in rgba)
        if len(points)==4:
            if self.vertex_count+6>6*4096: self.flush()
            a,b,c,d=points
            self._pack_quad(self.vertices,self.vertex_count*32,
                            *a,*uv,*tint,*b,*uv,*tint,*c,*uv,*tint,
                            *a,*uv,*tint,*c,*uv,*tint,*d,*uv,*tint)
            self.vertex_count+=6
        else:
            for i in range(1,len(points)-1):
                self._emit([points[0],points[i],points[i+1]],[uv]*3,tint)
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
        self._preview_atlas = None
        self._preview_regions = OrderedDict()
        self._preview_slots = []
        self._preview_size = None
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
            self._quad(x,y,w,h,0,0,1,1,tuple(c/255 for c in (*tint,a)))
            self.buffer.write(memoryview(self.vertices)[:self.vertex_count*32]); tex.use(0); self.vao.render(self.gl.TRIANGLES,vertices=self.vertex_count); self.vertex_count = 0; self.draws+=1
            result=pygame.Rect(x,y,w,h)
        else: result=self._blit_sprite(raw,dest,w,h,source.color if isinstance(source,Tinted) else (255,255,255))
        self._blend(0); return result
    def _flush_previews(self):
        if not self.vertex_count:
            return
        self.buffer.write(memoryview(self.vertices)[:self.vertex_count*32])
        self._preview_atlas.use(0)
        self.vao.render(self.gl.TRIANGLES, vertices=self.vertex_count)
        self.vertex_count = 0
        self.draws += 1

    def _ensure_preview_atlas(self, dimensions):
        w, h = dimensions
        side = min(4096 if w > 512 else 2048, self.atlas_size)
        if self._preview_atlas is None or self._preview_size != dimensions:
            if self._preview_atlas is not None:
                self._preview_atlas.release()
            self._preview_atlas = self.ctx.texture((side, side), 4)
            self._preview_atlas.filter = (self.gl.LINEAR, self.gl.LINEAR)
            self._preview_atlas.repeat_x = self._preview_atlas.repeat_y = False
            self._preview_size = dimensions
            self._preview_regions.clear()
            self._preview_slots = [(x, y) for y in range(0, side-h+1, h)
                                   for x in range(0, side-w+1, w)]
        return side

    @staticmethod
    def _preview_bounds(image):
        w,h = image.get_size()
        bounds = image.get_bounding_rect(min_alpha=1)
        if not bounds.width or not bounds.height:
            return 0,0,w,h
        return (max(0,bounds.left-2), max(0,bounds.top-2),
                min(w,bounds.right+2), min(h,bounds.bottom+2))

    def release_chunk_preview(self, image):
        region = self._preview_regions.pop(id(image), None)
        if region is not None:
            self._preview_slots.append(region[1])

    def preload_chunk_preview(self, image):
        if id(image) in self._preview_regions:
            return
        w,h = image.get_size()
        self._ensure_preview_atlas((w,h))
        if not self._preview_slots:
            return
        ax,ay = self._preview_slots.pop()
        self._preview_atlas.write(pygame.image.tobytes(image, 'RGBA'),
                                  viewport=(ax,ay,w,h), alignment=1)
        self._preview_regions[id(image)] = (image,(ax,ay),self._preview_bounds(image))
        self.uploads += 1

    def draw_chunk_previews(self, items, pixels_per_tile, active_center, chunk_size):
        if not items:
            return
        self.flush()
        self._blend(0)
        self.program['edge_count'].value = 0
        dimensions = items[0][0].get_size()
        w,h = dimensions
        side = self._ensure_preview_atlas(dimensions)
        if not self._preview_slots and not self._preview_regions:
            return
        self.program['preview_tile_px'].value = float(pixels_per_tile)
        self.program['preview_center'].value = tuple(map(float, active_center))
        self.program['preview_half_chunk'].value = float(chunk_size) / 2.0
        self.program['preview_mode'].value = 1
        pending = set()
        for image, x, y, width, height, tint, alpha in items:
            key = id(image)
            region = self._preview_regions.get(key)
            if region is None:
                if self._preview_slots:
                    ax, ay = self._preview_slots.pop()
                else:
                    evicted = next(iter(self._preview_regions))
                    if evicted in pending:
                        self._flush_previews()
                        pending.clear()
                    _, (ax, ay), _ = self._preview_regions.pop(evicted)
                self._preview_atlas.write(pygame.image.tobytes(image, 'RGBA'),
                                          viewport=(ax, ay, w, h), alignment=1)
                self.uploads += 1
                bounds = self._preview_bounds(image)
                self._preview_regions[key] = (image, (ax, ay), bounds)
            else:
                _, (ax, ay), bounds = region
                self._preview_regions.move_to_end(key)
            l,t,r,b = bounds
            u,v,U,V = (ax+l)/side,(ay+t)/side,(ax+r)/side,(ay+b)/side
            self._quad(x+l*width/w, y+t*height/h, (r-l)*width/w, (b-t)*height/h,
                       u,v,U,V,tuple(c/255 for c in (*tint, alpha)))
            pending.add(key)
        self._flush_previews()
        self.program['preview_mode'].value = 0

    def blit_fluid(self, source, x, bottom, height, tint):

        self._blend(0)
        w, h = source.get_size()
        if not w or not h: return
        r = pygame.Rect(0, 0, w, height)
        r.midbottom = (x, bottom)
        x, y = r.topleft
        u,v,U,V = self._region(source)
        alpha = source.get_alpha()
        self._quad(x,y,w,height,u,v,U,V,tuple(c/255 for c in (*tint, 255 if alpha is None else alpha)))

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
