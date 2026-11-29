import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)  # or rs.stream.depth

profile = pipeline.start(config)
try:
  color_profile = profile.get_stream(rs.stream.color)
  intrinsics = color_profile.as_video_stream_profile().get_intrinsics()

  fx = intrinsics.fx  # Focal length X (pixels)
  fy = intrinsics.fy  # Focal length Y (pixels)
  cx = intrinsics.ppx  # Principal point X (pixels)
  cy = intrinsics.ppy  # Principal point Y (pixels)

  print(f"fx={fx}, fy={fy}, cx={cx}, cy={cy}")
finally:
  pipeline.stop()
