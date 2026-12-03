# Filtered + latency-compensated rocket state (module 3, rocket_estimator), 100 Hz.
# header.stamp = the time this state is FOR (= publish time + prediction_horizon).
# header.frame_id = "base_link".
std_msgs/Header header

bool valid                              # false until enough measurements; also false when lost
geometry_msgs/Point position            # predicted body centroid
geometry_msgs/Vector3 velocity          # m/s
geometry_msgs/Vector3 acceleration      # m/s^2
geometry_msgs/Vector3 axis              # unit, tail -> nose
geometry_msgs/Vector3 angular_velocity  # spatial tilt rate (rad/s); spin about the body axis is unobservable (= 0)
float64 fit_residual                    # RMS position residual of the local fit (m)
float64 measurement_age                 # seconds since the last accepted measurement (image time)
float64 detection_rate                  # share of recent frames with an accepted detection, 0..1
float64 prediction_horizon              # tau used (s)
