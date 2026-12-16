import os
import sys
import threading


def main():
    import pygame
    closed = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.buffer.read(), closed.set()), daemon=True).start()
    os.environ['SDL_VIDEO_CENTERED'] = '1'
    pygame.display.init()
    try:
        image = pygame.image.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'splash', 'splash.png'))
        info = pygame.display.Info()
        w, h = image.get_size()
        scale = min(1.0, 640 / w, max(1, info.current_w - 80) / w, max(1, info.current_h - 80) / h)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        screen = pygame.display.set_mode(size, pygame.NOFRAME)
        pygame.display.set_caption('IsoFED')
        screen.fill((0, 0, 0))
        screen.blit(pygame.transform.smoothscale(image, size), (0, 0))
        pygame.display.flip()
        clock = pygame.time.Clock()
        while not closed.is_set():
            if any(event.type == pygame.QUIT for event in pygame.event.get()):
                break
            clock.tick(30)
    finally:
        pygame.display.quit()


if __name__ == '__main__':
    main()
