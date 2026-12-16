import math
import time
from copy import copy
from collections import OrderedDict

import pygame


class ChunkPreview:
    TILE = 48
    CACHE_LIMIT = 40
    FADE_SECONDS = 0.18
    BUILD_STEP_TILES = 8
    TINT_CACHE_LIMIT = 512

    def __init__(self):
        self.cache = OrderedDict()
        self.last_active = None
        self.active_state = None
        self.next_build = 0.0
        self.next_request = 0.0
        self.last_camera = None
        self.camera_velocity = (0.0, 0.0)
        self.enabled = True
        self.drawn = 0
        self.foreground = None
        self.pending = None
        self.tint_cache = OrderedDict()
        self.bake_ms = 0.0

    def clear(self):
        self.cache.clear()
        self.last_active = None
        self.active_state = None
        self.next_build = 0.0
        self.next_request = 0.0
        self.last_camera = None
        self.camera_velocity = (0.0, 0.0)
        self.drawn = 0
        self.foreground = None
        self.pending = None
        self.tint_cache.clear()
        self.bake_ms = 0.0

    def invalidate(self, cx, cy):
        if self.pending is not None and self.pending['key'][:2] == (cx, cy):
            self.pending['dirty'] = True
        for rotation in range(4):
            entry = self.cache.get((cx, cy, rotation))
            if entry is not None:
                entry['stamp'] = None

    def _dynamic_state(self, r, cx, cy):
        size = r.world.chunk_size
        stacks = r.objects.stacks
        fire = r.fire
        state = []
        for x in range(cx*size, (cx+1)*size):
            for y in range(cy*size, (cy+1)*size):
                key = (x,y)
                stack = stacks.get(key)
                if stack:
                    state.append((key, tuple((level, obj, round(r.objects.get_fill(x,y,level)*16))
                                             for level,obj in sorted(stack.items()))))
                if key in fire.ash:
                    state.append((key, int(fire.get_grass_darken(x,y)*32)))
        return tuple(state)

    def _dimensions(self, size):
        top = self.TILE * 6
        return size * self.TILE + 4, size * self.TILE // 2 + top + 2, top

    @staticmethod
    def _diamond(surface, color, x, y, half, quarter):
        pygame.draw.polygon(surface, color, (
            (x, y - quarter), (x + half, y),
            (x, y + quarter), (x - half, y)))

    def _build(self, r, chunk):
        steps = self._build_steps(r, chunk)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value

    def _build_steps(self, r, chunk):
        size = r.world.chunk_size
        width, height, top = self._dimensions(size)
        tile = self.TILE
        half, quarter = tile // 2, tile // 4
        surface = pygame.Surface((width, height), pygame.SRCALPHA)
        cx, cy = chunk['chunk_x'], chunk['chunk_y']
        rotation = r.camera_rotation
        corners = [rotation.to_view_space(x, y) for x in (0, size - 1) for y in (0, size - 1)]
        min_x = min(x for x, _ in corners)
        min_y = min(y for _, y in corners)
        local_tiles = []
        for x in range(size):
            for y in range(size):
                u, v = rotation.to_view_space(x, y)
                u, v = u - min_x, v - min_y
                local_tiles.append((u + v, u, v, x, y))
        local_tiles.sort()
        textures = r.texture_manager
        tinted = self.tint_cache
        seasons = copy(r.seasons)
        object_sprites = {}
        natural_pending = (cx, cy) not in r._pumpkin_chunks_done

        def blit(sprite, color, x, bottom):
            if sprite is None:
                return
            quantized = tuple(int(c) & ~7 for c in color)
            key = (id(sprite), quantized)
            entry = tinted.get(key)
            if entry is None:
                image = sprite.copy()
                image.fill((*quantized, 255), special_flags=pygame.BLEND_RGBA_MULT)
                tinted[key] = (sprite, image)
                if len(tinted) > self.TINT_CACHE_LIMIT:
                    tinted.popitem(last=False)
            else:
                tinted.move_to_end(key)
                image = entry[1]
            surface.blit(image, image.get_rect(midbottom=(x, bottom)))

        terrain = []
        left = r.world.loader.get_chunk(cx - 1, cy) if cx > 0 else None
        above = r.world.loader.get_chunk(cx, cy - 1) if cy > 0 else None
        heights = chunk['height_map']
        light_dx, light_dy = r.sun.get_light_direction()
        sun_strength = max(0.15, r.sun.get_elevation())
        mountain_biomes = ('mountains', 'high_peaks', 'snow')
        ambient, brightness = r.sun.get_ambient_tint()
        sun_blend = r.sun.TINT_BLEND
        sunlight = r.sun.apply_tint((255, 255, 255))
        light_scale = brightness * (1.0 - sun_blend)
        light_offset = tuple(c * sun_blend for c in ambient)
        for index, (_, u, v, x, y) in enumerate(local_tiles):
            wx, wy = cx * size + x, cy * size + y
            px = width // 2 + (u - v) * half
            py = top + quarter + (u + v) * quarter
            height_value = float(chunk['height_map'][x, y])
            py_raised = py - int(max(0.0, height_value) * 8 * tile / r.world.tile_size)
            tile_type = int(chunk['tile_map'][x, y])
            biome = r._biome_id_to_name[tile_type]
            fraction = r._deterministic_fraction(wx, wy, salt=17)
            color = r.world.get_tile_color(chunk, x, y, 0)
            color = tuple(max(0, min(255, int(c))) for c in color[:3])
            if biome in mountain_biomes or biome == 'hills':
                h2 = float(heights[x - 1, y]) if x > 0 else (float(left['height_map'][size - 1, y]) if left is not None else height_value)
                h3 = float(heights[x, y - 1]) if y > 0 else (float(above['height_map'][x, size - 1]) if above is not None else height_value)
                strength = 20 if biome == 'hills' else 40
                facing = (height_value - h2) * light_dx + (height_value - h3) * light_dy
                adjustment = int(facing * strength * sun_strength)
                if biome in mountain_biomes and height_value > 0.7:
                    adjustment += int((height_value - 0.7) * 70 * sun_strength)
                color = tuple(max(0, min(255, c + adjustment)) for c in color)
            elif biome in ('forest', 'dense_forest') and height_value > 0.02:
                adjustment = int((height_value - 0.08) * 24)
                color = tuple(max(0, min(255, c + adjustment)) for c in color)
            seasonal_ground = None
            base = r._GRASS_OVERLAY_TEXTURE_NAMES.get(biome, biome)
            if biome in ('grassland', 'dense_forest'):
                season_fraction = r._spring_ground_fraction(wx, wy) if biome == 'grassland' and seasons.season == 3 else fraction
                seasonal_ground = seasons.grass(base, season_fraction)
                if seasonal_ground != 'snow_t' and not textures.has_grass_overlay(seasonal_ground):
                    seasonal_ground = base if textures.has_grass_overlay(base) else None
            elif biome in r._WINTER_SNOW_BIOME_NAMES and seasons.season in (2, 3):
                if r._spring_ground_fraction(wx, wy) < seasons.extra_biome_snow_cover():
                    seasonal_ground = 'snow_t'
            elif biome == 'shallow_water' and r._ice_available:
                if seasons.frozen(r._deterministic_fraction(wx, wy, salt=29)):
                    seasonal_ground = 'ice'
            if seasonal_ground is not None:
                neutral = 255 if seasonal_ground == 'ice' else int(255 * max(0.6, min(1.0, 0.8 + height_value * 0.4)))
                color = (neutral,) * 3
            color = tuple(max(0, min(255, int(c * light_scale + a))) for c, a in zip(color, light_offset))
            stack = r.objects.get_stack_with_levels(wx, wy)
            if not stack and natural_pending:
                stack = r._natural_tile_stack(wx, wy, tile_type)
            stack_height = stack[-1][0] + 1 if stack else 0
            if stack_height:
                shadow = 1.0 - min(0.55, 0.12 * stack_height)
                color = tuple(int(c * shadow) for c in color)
            color = r.explosions.apply_darken(wx, wy, color)
            if r.digging.is_dug(wx, wy):
                color = r.digging.apply_darken(wx, wy, color)
            if seasonal_ground is not None:
                palette = r._season_ground_colors.get(seasonal_ground, (80, 120, 45))
                ground = tuple(c * t // 255 for c, t in zip(palette, color))
            else:
                ground = color
            self._diamond(surface, ground, px, py, half, quarter)
            terrain.append((wx, wy, px, py_raised, py, biome, base, seasonal_ground, color, ground, fraction, stack))
            if (index + 1) % self.BUILD_STEP_TILES == 0:
                yield

        for index, (wx, wy, px, py, flat_y, biome, base, seasonal_ground, color, ground, fraction, stack) in enumerate(terrain):
            bottom = py + quarter
            self._diamond(surface, ground, px, py, half, quarter)
            if seasonal_ground is None:
                blit(textures.get_diamond_texture(biome, half, quarter), color, px, bottom)
            grass_name = seasonal_ground or base
            grass = textures.get_grass_overlay(grass_name, tile)
            if grass is None and grass_name == 'snow_t':
                grass = textures.get_tree_overlay('snow_t', tile)
            grass_color = color
            if biome == 'dense_forest':
                darken = r.fire.get_grass_darken(wx, wy)
                if darken > 0:
                    grass_color = tuple(int(c * (1.0 - 0.6 * darken)) for c in color)
            blit(grass, grass_color, px, bottom)
            overlay = r._TREE_OVERLAY_TEXTURE_NAMES.get(biome)
            if overlay:
                blit(textures.get_tree_overlay(overlay, tile), color, px, bottom)
            if biome == 'dense_forest' and not stack and r._tile_has_tree(wx, wy):
                tree = textures.get_tree_overlay(seasons.tree(fraction), tile)
                if tree is None:
                    tree = textures.get_tree_overlay('dense_forest', tile)
                blit(tree, color, px, bottom)
            if biome == 'grassland' and r._flower_variants and seasons.flowers_visible(fraction) and r._tile_has_flower(wx, wy):
                variant = r._tile_flower_variant(wx, wy, r._flower_variants)
                blit(textures.get_flower_texture(variant, tile), color, px, bottom)
            stone_variants = r._stone_variants_by_biome.get(biome)
            if stone_variants and r._tile_has_stone(wx, wy):
                variant = r._tile_stone_variant(wx, wy, stone_variants)
                blit(textures.get_stone_texture(variant, tile), color, px, bottom)

            for level, object_type, mirrored in stack:
                fill = r.objects.get_fill(wx, wy, level)
                fill = round(fill * 16) / 16.0
                key = (object_type, mirrored, fill)
                if key not in object_sprites:
                    object_sprites[key] = r.objects.get_lod_sprite(
                        object_type, tile, mirrored, r._rail_rotation_fn, fill)
                sprite, level_scale = object_sprites[key]
                object_bottom = flat_y + quarter - int(level * tile * level_scale)
                if sprite is None:
                    r.objects._draw_placeholder_cube(surface, px, object_bottom, half, quarter,
                                                     sunlight, mirrored=mirrored)
                else:
                    blit(sprite, sunlight, px, object_bottom)
            if (index + 1) % self.BUILD_STEP_TILES == 0:
                yield

        return surface

    @staticmethod
    def _season_stamp(seasons):
        season, progress = seasons.season, seasons.progress
        if season in (0, 2):
            progress = min(progress, 3.0)
        elif season == 1:
            last_change = max((t for t in (1, 3, 5, 7, 8, 9) if t <= progress), default=None)
            progress = 0.0 if last_change is None else min(progress, last_change + 1.0)
        return season, int(progress * 8)

    def render(self, r, active_ready=True):
        self.drawn = 0
        self.foreground = None
        self.bake_ms = 0.0
        if not self.enabled or not r.gpu_enabled or r.current_layer != 0:
            self.last_camera = None
            self.pending = None
            return

        now = time.monotonic()
        tile = 48 if r.screen.atlas_size >= 4096 else 24
        if tile != self.TILE:
            self.TILE = tile
            self.clear()

        world = r.world
        size = world.chunk_size
        width, height, top = self._dimensions(size)
        pixels_per_tile = world.tile_size * r.current_zoom
        zoom = pixels_per_tile / self.TILE
        active = (r.current_chunk_x, r.current_chunk_y)
        rotation = r.camera_rotation.get_rotation_steps()
        if self.last_active != active:
            if self.last_active is not None:
                if self._dynamic_state(r, *self.last_active) != self.active_state:
                    self.invalidate(*self.last_active)
            self.last_active = active
            self.active_state = self._dynamic_state(r, *active)

        camera_x = r.world_camera_x / world.tile_size
        camera_y = r.world_camera_y / world.tile_size
        if self.last_camera is not None:
            last_x, last_y, last_time = self.last_camera
            elapsed = max(0.008, min(0.25, now - last_time))
            vx = max(-60.0, min(60.0, (camera_x - last_x) / elapsed))
            vy = max(-60.0, min(60.0, (camera_y - last_y) / elapsed))
            self.camera_velocity = (self.camera_velocity[0] * 0.65 + vx * 0.35,
                                    self.camera_velocity[1] * 0.65 + vy * 0.35)
        else:
            self.camera_velocity = (0.0, 0.0)
        self.last_camera = (camera_x, camera_y, now)

        look_x = max(-size, min(size, self.camera_velocity[0] * 1.5))
        look_y = max(-size, min(size, self.camera_velocity[1] * 1.5))
        predict_x, predict_y = camera_x + look_x, camera_y + look_y
        p_u, p_v = r.camera_rotation.to_view_space(look_x, look_y)
        projected_x = (p_u - p_v) * pixels_per_tile / 2
        projected_y = (p_u + p_v) * pixels_per_tile / 4
        margin = pixels_per_tile * 5.0
        view_left = min(0.0, projected_x) - margin
        view_top = min(0.0, projected_y) - margin
        view_right = max(r.screen_width, r.screen_width + projected_x) + margin
        view_bottom = max(r.screen_height, r.screen_height + projected_y) + margin
        radius = max(3, r.preload_radius)
        sunlight = r.sun.apply_tint((255, 255, 255))
        stamp = (self._season_stamp(r.seasons), int(r.sun.get_time_of_day() * 8))
        candidates = []
        for cx in range(max(0, active[0] - radius), min(world.num_chunks_x, active[0] + radius + 1)):
            for cy in range(max(0, active[1] - radius), min(world.num_chunks_y, active[1] + radius + 1)):
                center_x = cx * size + (size - 1) / 2
                center_y = cy * size + (size - 1) / 2
                sx, sy = r.world_to_screen(center_x, center_y)
                left = sx - width * zoom / 2
                upper = sy - (top + size * self.TILE / 4) * zoom
                right = left + width * zoom
                bottom = upper + height * zoom
                if right <= view_left or left >= view_right or bottom <= view_top or upper >= view_bottom:
                    continue
                visible = right > 0 and left < r.screen_width and bottom > 0 and upper < r.screen_height
                key = (cx, cy, rotation)
                entry = self.cache.get(key)
                distance = math.hypot(center_x - predict_x, center_y - predict_y)
                vx, vy = r.camera_rotation.to_view_space(center_x, center_y)
                candidates.append((key, left, upper, distance, vx + vy, entry, visible))

        if len(candidates) > self.CACHE_LIMIT:
            candidates.sort(key=lambda c: (not c[6], c[0][:2] != active, c[3]))
            candidates = candidates[:self.CACHE_LIMIT]

        if now >= self.next_request:
            missing = [c for c in candidates if c[5] is None]
            missing.sort(key=lambda c: (not c[6], c[3]))
            for key, _, _, _, _, _, _ in missing[:8]:
                if not world.loader.is_loaded(key[0], key[1]):
                    world.loader.request_load(key[0], key[1])
            self.next_request = now + 0.20

        moving = max(abs(v) for v in self.camera_velocity) > 0.5
        candidate_keys = {c[0] for c in candidates}
        if self.pending is not None:
            if (self.pending['key'] not in candidate_keys
                    or self.pending['stamp'][0][0] != stamp[0][0]):
                self.pending = None

        if self.pending is None and now >= self.next_build:
            edge_distance = min(camera_x - active[0] * size, (active[0] + 1) * size - camera_x,
                                camera_y - active[1] * size, (active[1] + 1) * size - camera_y)
            needed = []
            for candidate in candidates:
                key, _, _, distance, _, entry, visible = candidate
                is_active = key[:2] == active
                if entry is None:
                    rank = 0 if visible and not is_active else 2
                    age = 0.0
                else:
                    cached_stamp = entry['stamp']
                    if cached_stamp == stamp:
                        continue
                    season_changed = cached_stamp is None or cached_stamp[0] != stamp[0]
                    if is_active:
                        if edge_distance > 5.0 or now - entry['built'] < 0.25:
                            continue
                        if not season_changed and moving:
                            continue
                    if season_changed:
                        rank = 1 if visible and not is_active else 2 if is_active else 3
                    elif visible and not is_active:
                        rank = 4
                    elif moving:
                        continue
                    else:
                        rank = 5
                    age = entry['built']
                needed.append((rank, age, distance, candidate))
            needed.sort(key=lambda item: (item[0], item[1], item[2]))
            for rank, _, _, candidate in needed:
                key, _, _, _, _, old, visible = candidate
                chunk = world.loader.get_chunk(key[0], key[1])
                if chunk is None:
                    continue
                self.pending = {
                    'key': key, 'steps': self._build_steps(r, chunk),
                    'stamp': stamp, 'sunlight': sunlight, 'dirty': False,
                    'rank': rank,
                }
                break

        if self.pending is not None:
            start = time.perf_counter()
            budget = 0.0025 if r.dt > 1.8 else 0.0030
            job = self.pending
            try:
                while time.perf_counter() - start < budget:
                    next(job['steps'])
            except StopIteration as done:
                key = job['key']
                old = self.cache.get(key)
                visible = next((c[6] for c in candidates if c[0] == key), False)
                self.cache[key] = {
                    'image': done.value,
                    'stamp': None if job['dirty'] else job['stamp'],
                    'sunlight': job['sunlight'], 'built': now,
                    'born': old['born'] if old else now if visible else now - self.FADE_SECONDS,
                }
                self.cache.move_to_end(key)
                if old is not None:
                    r.screen.release_chunk_preview(old['image'])
                protected = {c[0] for c in candidates if c[6] or c[0][:2] == active}
                while len(self.cache) > self.CACHE_LIMIT:
                    victim = next((k for k in self.cache if k not in protected), next(iter(self.cache)))
                    removed = self.cache.pop(victim)
                    r.screen.release_chunk_preview(removed['image'])
                if not visible:
                    r.screen.preload_chunk_preview(done.value)
                self.pending = None
                self.next_build = now + (0.015 if job['rank'] <= 3 else 0.10)
            self.bake_ms = (time.perf_counter() - start) * 1000

        center_x = active[0] * size + (size - 1) / 2
        center_y = active[1] * size + (size - 1) / 2
        center = r.world_to_screen(center_x, center_y)
        avx, avy = r.camera_rotation.to_view_space(center_x, center_y)
        active_depth = avx + avy
        behind, foreground = [], []
        for key, left, upper, distance, depth, _, visible in sorted(candidates, key=lambda c: c[4]):
            if not visible or (key[:2] == active and active_ready):
                continue
            entry = self.cache.get(key)
            if entry is None:
                continue
            self.cache.move_to_end(key)
            tint = tuple(255 * current / max(1, cached) for current, cached in zip(sunlight, entry['sunlight']))
            opacity = min(1.0, max(0.0, (now - entry['born']) / self.FADE_SECONDS))
            if opacity > 0:
                batch = foreground if depth > active_depth else behind
                batch.append((entry['image'], left, upper, width * zoom, height * zoom, tint, int(255 * opacity)))

        if behind:
            r.screen.draw_chunk_previews(behind, pixels_per_tile, center, size)
        if foreground:
            self.foreground = (foreground, pixels_per_tile, center, size)
        self.drawn = len(behind) + len(foreground)

    def render_foreground(self, r):
        if self.foreground is not None:
            r.screen.draw_chunk_previews(*self.foreground)
            self.foreground = None
