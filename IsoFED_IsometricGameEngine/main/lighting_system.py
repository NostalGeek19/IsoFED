import math
import pygame
from gpu_world import circle


class Light:
    __slots__ = ('tile_x', 'tile_y', 'color', 'radius', 'intensity', 'grounded')

    def __init__(self, tile_x, tile_y, color=(255, 180, 90), radius=3.5, intensity=1.0, grounded=True):
        self.tile_x = tile_x
        self.tile_y = tile_y
        self.color = color          
        self.radius = radius        
        self.intensity = intensity  
        self.grounded = grounded


class LightingSystem:

    def __init__(self):
        self._render_buckets = None
        self._geometry = {}
        self._frame_boost = {}
        self._occupancy = None
        self._layout = None
        self.cache_hits = 0
        self.cache_misses = 0
        self.lights = {}

    def toggle_light_at(self, tile_x, tile_y, color=(255, 180, 90), radius=3.5, intensity=1.0):
        key = (int(tile_x), int(tile_y))
        if key in self.lights:
            del self.lights[key]
            return False
        self.lights[key] = Light(key[0], key[1], color, radius, intensity)
        return True

    def has_light_at(self, tile_x, tile_y):
        return (int(tile_x), int(tile_y)) in self.lights

    def remove_all(self):
        self.lights.clear()

    def get_lights(self):
        return list(self.lights.values())

    def count(self):
        return len(self.lights)

    def prepare_render(self, occupied=None):
        if not self.lights:
            self._render_buckets = None
            self._geometry.clear()
            self._frame_boost.clear()
            self._layout = None
            self._occupancy = None
            self.cache_hits = self.cache_misses = 0
            return

        occupancy = frozenset(occupied) if occupied is not None else None
        if occupancy is None or occupancy != self._occupancy:
            self._geometry.clear()
        self._occupancy = occupancy
        layout = tuple((key, light.tile_x, light.tile_y, light.radius)
                       for key, light in self.lights.items())
        if layout != self._layout:
            buckets = {}
            for key, x, y, radius in layout:
                if radius <= 0:
                    continue
                for bx in range(math.floor((x-radius)/8), math.floor((x+radius)/8)+1):
                    for by in range(math.floor((y-radius)/8), math.floor((y+radius)/8)+1):
                        buckets.setdefault((bx, by), []).append(key)
            self._cached_buckets = buckets
            self._layout = layout
            self._geometry.clear()
        self._render_buckets = self._cached_buckets
        self._frame_boost.clear()
        self.cache_hits = self.cache_misses = 0

    def get_tile_light_boost(self, world_x, world_y, occlusion_fn=None, for_ground=False):
        if not self.lights:
            return (0, 0, 0)
        active = self._render_buckets is not None

        cacheable = active and self._occupancy is not None
        target = (world_x, world_y, occlusion_fn is not None)
        result_key = (target, for_ground)
        if cacheable and result_key in self._frame_boost:
            self.cache_hits += 1
            return self._frame_boost[result_key]
        geometry = self._geometry.get(target) if cacheable else None
        if geometry is None:
            self.cache_misses += 1
            geometry = []
            candidates = self._render_buckets.get((math.floor(world_x/8), math.floor(world_y/8)), ()) if active else self.lights
            for key in candidates:
                light = self.lights.get(key)
                if light is None or light.radius <= 0:
                    continue
                dx, dy = world_x-light.tile_x, world_y-light.tile_y
                dist_sq = dx*dx + dy*dy
                if dist_sq >= light.radius*light.radius:
                    continue
                if occlusion_fn is not None and occlusion_fn((light.tile_x, light.tile_y), (world_x, world_y)):
                    continue
                falloff = (1.0-math.sqrt(dist_sq)/light.radius)**2
                geometry.append((key, falloff, dist_sq == 0))
            if cacheable:
                if len(self._geometry) >= 8192:
                    self._geometry.clear()
                self._geometry[target] = geometry
        else:
            self.cache_hits += 1
        r = g = b = 0.0
        for key, falloff, same_tile in geometry:
            light = self.lights.get(key)
            if light is None or (for_ground and same_tile and not light.grounded):
                continue
            strength = falloff * light.intensity * 90.0
            r += light.color[0]/255.0 * strength
            g += light.color[1]/255.0 * strength
            b += light.color[2]/255.0 * strength
        result = (r, g, b)
        if cacheable:
            self._frame_boost[result_key] = result
        return result

    def render(self, screen, world_to_screen_fn, pixels_per_tile, clip_rect=None, chunk_bounds=None):
        return

    def render_placement_markers(self, screen, world_to_screen_fn, pixels_per_tile):
        if not self.lights:
            return
        screen_w, screen_h = screen.get_size()
        for key, light in self.lights.items():
            screen_x, screen_y = world_to_screen_fn(light.tile_x, light.tile_y)
            if -20 <= screen_x <= screen_w + 20 and -20 <= screen_y <= screen_h + 20:
                r = max(2, int(pixels_per_tile * 0.06))
                circle(screen, (255, 215, 0), (int(screen_x), int(screen_y)), r, 1)
