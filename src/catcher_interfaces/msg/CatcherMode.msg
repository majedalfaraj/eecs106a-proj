# Supervisor state (module 9, catch_supervisor). Published latched (transient local) on change and at 2 Hz.
string INIT=INIT
string SEARCH=SEARCH
string TRACK=TRACK
string APPROACH=APPROACH
string CLAMP=CLAMP
string VERIFY=VERIFY
string BRAKE=BRAKE
string HOLD=HOLD
string RETREAT=RETREAT
string SAFE_STOP=SAFE_STOP

std_msgs/Header header
string state
uint32 retry_count             # consecutive misses since the last success / operator 'g'
builtin_interfaces/Time entered
