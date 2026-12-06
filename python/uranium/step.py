STEP_FRAMES = 6


def check(step_frames: int) -> int:
    s = int(step_frames)
    if s <= 0 or s % 2:
        raise ValueError(f"step length {step_frames} frames: must be a positive even number (048-R1)")
    return s


def frame_of(step: int, step_frames: int = STEP_FRAMES) -> int:
    return 1 + step_frames * step


def step_of(frame: int, step_frames: int = STEP_FRAMES) -> int:
    return 0 if frame == 0 else (frame - 1) // step_frames


def count(last_frame: int, step_frames: int = STEP_FRAMES) -> int:
    return 0 if last_frame < 1 else (last_frame - 1) // step_frames + 1
