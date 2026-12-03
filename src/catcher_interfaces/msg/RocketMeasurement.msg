# One detection from one camera frame (module 2, rocket_detector).
# header.stamp = the IMAGE timestamp (not the time of publishing).
# header.frame_id = "base_link". All vectors below are in base_link.
std_msgs/Header header

bool detected                    # false: no blob this frame (other fields undefined)
geometry_msgs/Point position     # body centroid, pushed back by one body radius along the view ray
geometry_msgs/Vector3 axis       # unit vector along the rocket body, tail -> nose (points "up", +z of base_link >= 0)
bool depth_valid                 # false: too close / no depth, position is a guess from the 2D centroid
float64 pixel_u                  # blob centroid in the color image (pixels)
float64 pixel_v
float64 blob_area_px             # blob area in pixels
float64 valid_depth_fraction     # share of blob pixels that had usable depth, 0..1
float64 elongation               # sqrt(lambda1 / lambda2) of the 3D point covariance (stick-like >> 1)
