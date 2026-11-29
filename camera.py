import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)  # or rs.stream.depth
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

profile = pipeline.start(config)
align = rs.align(rs.stream.color)

try:
    color_profile = profile.get_stream(rs.stream.color)
    intrinsics = color_profile.as_video_stream_profile().get_intrinsics()
    frames = pipeline.wait_for_frames()
    aligned_frames = align.process(frames)
    depth_frame = aligned_frames.get_depth_frame()

    fx = intrinsics.fx  # Focal length X (pixels)
    fy = intrinsics.fy  # Focal length Y (pixels)
    cx = intrinsics.ppx  # Principal point X (pixels)
    cy = intrinsics.ppy  # Principal point Y (pixels)

    def get_pixel_coordinates(x,y):
        z_coordinate = depth_frame.get_distance(x, y)  # Depth in meters
        x_coordinate = ((x - cx)*z_coordinate) / fx
        y_coordinate = ((y - cy)*z_coordinate) / fy

        return x_coordinate, y_coordinate, z_coordinate
    x, y, z = get_pixel_coordinates(320, 240)
    print(x,y,z)
finally:
  pipeline.stop()
