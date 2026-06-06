import numpy as np

class Checker:
    def __init__(self, resolution, tile_size):
        if resolution % (2 * tile_size) != 0:
            # We need to handle cases where resolution is not divisible by 2*tile_size
            pass
        self.resolution = resolution
        self.tile_size = tile_size
        self.output = None

    def draw(self):
        # Create a single tile unit (2x2 tiles)
        # Top-left is black (0), top-right is white (1)
        # Bottom-left is white (1), bottom-right is black (0)
        # Wait, the test says "starts with a black tile in the upper left corner"
        # 0 is black, 1 is white.
        unit = np.zeros((2 * self.tile_size, 2 * self.tile_size))
        unit[self.tile_size:, :self.tile_size] = 1
        unit[:self.tile_size, self.tile_size:] = 1
        
        num_units = int(np.ceil(self.resolution / (2 * self.tile_size)))
        self.output = np.tile(unit, (num_units, num_units))[:self.resolution, :self.resolution]
        return self.output.copy()

class Circle:
    def __init__(self, resolution, radius, position):
        self.resolution = resolution
        self.radius = radius
        self.position = position # (x, y) where x is horizontal (column), y is vertical (row)?
        # Test says: center at (512, 256) for 1024x1024.
        # meshgrid(x, y) where x is columns, y is rows.
        self.output = None

    def draw(self):
        x = np.arange(self.resolution)
        y = np.arange(self.resolution)
        # meshgrid returns (columns_grid, rows_grid)
        xx, yy = np.meshgrid(x, y)
        # distance from center
        dist = np.sqrt((xx - self.position[0])**2 + (yy - self.position[1])**2)
        self.output = dist <= self.radius
        return self.output.copy()

class Spectrum:
    def __init__(self, resolution):
        self.resolution = resolution
        self.output = None

    def draw(self):
        # Create an RGB spectrum
        # R increases left to right
        # G increases top to bottom
        # B decreases left to right
        
        self.output = np.zeros((self.resolution, self.resolution, 3))
        x = np.linspace(0, 1, self.resolution)
        y = np.linspace(0, 1, self.resolution)
        xx, yy = np.meshgrid(x, y)
        
        self.output[:, :, 0] = xx
        self.output[:, :, 1] = yy
        self.output[:, :, 2] = 1 - xx
        
        return self.output.copy()
