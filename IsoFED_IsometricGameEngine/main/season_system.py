class SeasonSystem:
    SPEED_LEVELS = (1, 2, 4, 8, 16, 30)
    DAY_SECONDS = 600
    DAY_NS = DAY_SECONDS * 1_000_000_000
    MONTH_SECONDS = 6000.0
    NAMES = ('Summer', 'Autumn', 'Winter', 'Spring')
    CLEAR = ((25, 60), (40, 85), (15, 40), (110, 220))
    WET = ((20, 45), (15, 35), (25, 60), (10, 25))

    def __init__(self):
        self.reset()

    def reset(self):
        self.days = 0.0
        self._elapsed_ns = 0
        self.speed = 1

    def increase_speed(self):
        self.speed = next((level for level in self.SPEED_LEVELS if level > self.speed), self.SPEED_LEVELS[-1])

    def decrease_speed(self):
        self.speed = next((level for level in reversed(self.SPEED_LEVELS) if level < self.speed), self.SPEED_LEVELS[0])

    @property
    def season(self):
        return int(self.days % 40) // 10

    @property
    def progress(self):
        return self.days % 10

    def update(self, dt, sun):
        self.advance(round(max(0, dt) * 1_000_000_000), sun)

    def advance(self, elapsed_ns, sun):
        if not sun.paused:
            self._elapsed_ns += max(0, elapsed_ns) * self.speed
        self.days = self._elapsed_ns / self.DAY_NS
        sun.day_length = self.DAY_SECONDS
        sun.set_time(0.5 + (self._elapsed_ns % self.DAY_NS) / self.DAY_NS)

    @property
    def continuous_snow(self):
        return self.season == 2 or (self.season == 1 and self.progress >= 6.0)

    def stage(self, fraction, tree=False):
        season, progress = self.season, self.progress
        delay = max(0.0, min(1.0, fraction)) * 0.9
        if season == 0:
            return 0
        if season == 1:
            thresholds = (1.0, 3.0, 5.0, 9.0) if tree else (1.0, 3.0, 7.0, 8.0, 9.0)
            return sum(progress >= t + delay for t in thresholds)
        if season == 2:
            return 4 if tree else 5
        if tree:
            return 0 if progress >= 8.0 + delay else 6 if progress >= 4.0 + delay else 5 if progress >= 1.0 + delay else 4
        return 0 if progress >= 7.5 + delay else 1 if progress >= 5.0 + delay else 4 if progress >= 1.0 + delay else 5

    def spring_snow_cover(self):
        levels = (1.0, 0.90, 0.75, 0.55, 0.35, 0.25, 0.15, 0.08, 0.03, 0.01, 0.0)
        day = min(9, int(self.progress))
        return levels[day] + (levels[day + 1] - levels[day]) * (self.progress - day)

    def extra_biome_snow_cover(self):
        if self.season == 2:
            return min(1.0, self.progress / 3.0)
        if self.season == 3:
            return self.spring_snow_cover()
        return 0.0

    def grass(self, name, fraction):
        if name == 'grassland' and self.season == 3:
            cover = self.spring_snow_cover()
            if fraction < cover:
                return 'snow_t'
            return name
        stage = self.stage(fraction)
        if stage == 5:
            return 'snow_t'
        if name in ('grassland', 'grass_dense_forest') and stage == 4 and self.season == 1:
            stage = 3
        return f'{name}_s{stage}' if stage else name

    def tree(self, fraction):
        stage = self.stage(fraction, True)
        return f'dense_forest_s{stage}' if stage else 'dense_forest'

    def flowers_visible(self, fraction):
        if self.season == 0:
            return self.progress >= 0.25 + 2.75 * max(0.0, min(1.0, fraction))
        return self.season == 1 and self.stage(fraction) == 0

    def frozen(self, fraction):
        delay = max(0.0, min(1.0, fraction))
        if self.season == 2:
            return self.progress >= 0.1 + 2.9 * delay
        if self.season == 3:
            return self.progress < 0.1 + 2.9 * delay
        return False

    def snowy(self, fraction):
        return self.stage(fraction) == 5

    def status(self):
        return f'{self.NAMES[self.season]} | Day {int(self.progress)+1} / 10 | Year {int(self.days//40)+1}'
