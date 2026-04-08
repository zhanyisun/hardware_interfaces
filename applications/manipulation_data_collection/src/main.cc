#include <unistd.h>
#include <fcntl.h>
#include <termios.h>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <Eigen/Geometry>
#include <linux/input.h>

// Flush any buffered characters from stdin (both kernel and stdio buffers)
void flush_stdin() {
  tcflush(STDIN_FILENO, TCIFLUSH);
  int flags = fcntl(STDIN_FILENO, F_GETFL, 0);
  fcntl(STDIN_FILENO, F_SETFL, flags | O_NONBLOCK);
  while (getchar() != EOF) {}
  clearerr(stdin);
  fcntl(STDIN_FILENO, F_SETFL, flags);
}

// Wait for a single key-down event of the given keycode on an input device.
// Flushes any buffered events first to avoid double-triggers.
// Returns the keycode that was pressed, or -1 on error.
int wait_for_ext_key(int fd, int keycode) {
  struct input_event ev;
  // flush buffered events
  int flags = fcntl(fd, F_GETFL, 0);
  fcntl(fd, F_SETFL, flags | O_NONBLOCK);
  while (read(fd, &ev, sizeof(ev)) > 0) {}
  fcntl(fd, F_SETFL, flags);  // restore blocking
  // wait for key-down (value==1, not repeat==2)
  while (true) {
    ssize_t n = read(fd, &ev, sizeof(ev));
    if (n != (ssize_t)sizeof(ev)) continue;
    if (ev.type == EV_KEY && ev.code == keycode && ev.value == 1)
      return keycode;
  }
}

#include <yaml-cpp/yaml.h>

#include <RobotUtilities/spatial_utilities.h>
#include <RobotUtilities/timer_linux.h>

#include <table_top_manip/manip_server.h>

/* 
data/
  episode_xxxx/
    rgb/
      0000.jpg
      0001.jpg
      ...
    low_dim_data.json
*/

// Minimal 2‐point SE(3) interpolator using Eigen
struct SE3Interpolator {
  double t0, t1;
  Eigen::Vector3d p0, p1;
  Eigen::Quaterniond q0, q1;

  SE3Interpolator(double _t0, double _t1,
                  const Eigen::Vector3d& _p0,
                  const Eigen::Vector3d& _p1,
                  const Eigen::Quaterniond& _q0,
                  const Eigen::Quaterniond& _q1)
    : t0(_t0), t1(_t1), p0(_p0), p1(_p1), q0(_q0), q1(_q1) {}

  // returns a 7×1 vector [x,y,z, w,x,y,z]
  RUT::Vector7d operator()(double t) const {
    double α = (t - t0) / (t1 - t0);
    Eigen::Vector3d pi = p0 * (1 - α) + p1 * α;
    Eigen::Quaterniond qi = q0.slerp(α, q1);
    RUT::Vector7d out;
    out << pi.x(), pi.y(), pi.z(),
           qi.w(), qi.x(), qi.y(), qi.z();
    return out;
  }
};


void main_print(const std::string& msg) {
  std::cout << "================================================" << std::endl;
  std::cout << "== Main Stage" << std::endl;
  std::cout << "== " << msg << std::endl;
  std::cout << "================================================" << std::endl;
}

int main() {
  // read config files
  const char* hw_config_dir = std::getenv("DICE_HARDWARE_CONFIG_FOLDERS");
  if (hw_config_dir == nullptr) {
    std::cerr << "ERROR: DICE_HARDWARE_CONFIG_FOLDERS not set. "
              << "Run: source prepare.sh" << std::endl;
    return 1;
  }
  const std::string config_path =
      std::string(hw_config_dir) + "/single_arm_data_collection.yaml";

  ManipServer server(config_path);

  // Open external keyboard for episode control (key 'b' = keycode 48)
  YAML::Node config = YAML::LoadFile(config_path);
  std::string ext_kbd_path = config["key_event_device"].as<std::string>();
  int ext_kbd_fd = open(ext_kbd_path.c_str(), O_RDONLY);
  if (ext_kbd_fd == -1) {
    std::cerr << "Warning: Cannot open external keyboard: " << ext_kbd_path << std::endl;
  }
  const int EXT_KEY_B = 48;

  // wait for threads to be ready
  while (!server.is_ready()) {
    std::cout << "Waiting for server to be ready." << std::endl;
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
  }

  // use all dofs for compliance
  RUT::Matrix6d Tr = RUT::Matrix6d::Identity();
  int n_af = 6;
  server.set_force_controlled_axis(Tr, n_af, 0);
  if (server.is_bimanual()) {
    server.set_force_controlled_axis(Tr, n_af, 1);
  }

  // use high stiffness
  server.set_high_level_maintain_position();
  RUT::Matrix6d hard_stiff = RUT::Matrix6d::Identity() * 5000.0;
  server.set_stiffness_matrix(hard_stiff, 0);
  if (server.is_bimanual()) server.set_stiffness_matrix(hard_stiff, 1);

  // Main loop
  RUT::Timer duration_timer;
  while (true) {

    {
      // A) grab current vs. home
      auto buf     = server.get_pose(1, /*robot_id=*/0);
      RUT::Vector7d current = buf.col(0);
      RUT::Vector7d home;
      auto reset_pose = config["reset_pose"];
      for (int i = 0; i < 7; ++i)
        home(i) = reset_pose[i].as<double>();
      // B) build timestamps: total 2s, head-start 100ms
      const int    N         = 100;
      const double total_dur = 2.0;
      const double rot_dur   = 0.05;   // finish rotating in 0.05s!
      Eigen::VectorXd ts   = Eigen::VectorXd::LinSpaced(N, 0.0, total_dur);
      Eigen::VectorXd tms(N);
      double now_ms = server.get_timestamp_now_ms();
      for (int i = 0; i < N; ++i) {
        tms[i] = now_ms + 100.0 + ts[i]*1000.0;
      }

      // C) position + quaternion endpoints
      Eigen::Vector3d p0 = current.head<3>(), p1 = home.head<3>();
      Eigen::Quaterniond q0{current(3), current(4), current(5), current(6)},
                        q1{home(3),    home(4),    home(5),    home(6)};
      q0.normalize(); q1.normalize();
      if (q0.dot(q1) < 0.0) q1.coeffs() = -q1.coeffs();

      // D) build homing traj
      Eigen::MatrixXd homing(7, N);
      for (int i = 0; i < N; ++i) {
        double t = ts[i];
        // rotation alpha climbs to 1 by rot_dur
        double α_rot = std::min(1.0, t/rot_dur);
        Eigen::Quaterniond qi = q0.slerp(α_rot, q1);

        // translation holds until rot_dur, then linearly to 1 over [rot_dur, total_dur]
        double α_pos = (t <= rot_dur)
                      ? 0.0
                      : (t - rot_dur) / (total_dur - rot_dur);
        Eigen::Vector3d pi = p0*(1-α_pos) + p1*α_pos;

        homing.col(i) << pi.x(), pi.y(), pi.z(),
                        qi.w(), qi.x(), qi.y(), qi.z();
      }
      std::cout << "[DBG] homing first: " << homing.col(0).transpose() << "\n"
                << "[DBG] homing last:  " << homing.col(N-1).transpose() << "\n";

      // E) build a stiffness profile with even harder rotation gains
      Eigen::MatrixXd S(6, N*6);
      Eigen::Matrix<double,6,6> stiff_val;
      stiff_val.setZero();
      // 5000 N/m trans gain, 20000 N·m/rad rotational gain
      stiff_val.diagonal() << 5000, 5000, 5000, 20000, 20000, 20000;
      for (int i = 0; i < N; ++i) {
        S.block<6,6>(0, i*6) = stiff_val;
      }

      // F) schedule it
      server.clear_cmd_buffer();
      server.schedule_stiffness(S, tms, /*robot_id=*/0);
      server.schedule_waypoints(homing,   tms, /*robot_id=*/0);
      std::cout << "[DBG] Scheduled homing + stiff from +100ms → +"
                << (100 + total_dur*1000) << "ms\n";

      // G) let it run & log
      for (int s = 1; s <= int(total_dur)+1; ++s) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        RUT::Vector7d np = server.get_pose(1, /*robot_id=*/0).col(0);
        std::cout << "[DBG] after " << s << "s: " << np.transpose() << "\n";
      }

      // H) lock into stiff hold so it won’t sag
      // I prob don't need this
      server.set_high_level_maintain_position();
    }


    server.set_high_level_maintain_position();
    main_print(
        "Robot should be release now. Robot wrench calibration will start in "
        "1s.");
    sleep(1);
    main_print("Calibrating ....");
    server.calibrate_robot_wrench(100);
    main_print(
        "Done calibration. Hold the robot and press 'b' on external keyboard "
        "to start a new episode.");
    wait_for_ext_key(ext_kbd_fd, EXT_KEY_B);
    duration_timer.tic();

    // set the robot to be compliant
    server.set_high_level_free_jogging();
    server.start_listening_key_events();

    // start saving data
    server.start_saving_data_for_a_new_episode();
    main_print(
        "[main] Recording in progress. Press 'b' on external keyboard to "
        "finish the episode.");
    // wait for user to stop the episode
    wait_for_ext_key(ext_kbd_fd, EXT_KEY_B);

    server.stop_listening_key_events();
    server.set_high_level_maintain_position();
    double episode_duration_s = duration_timer.toc_ms() / 1000.0;
    std::cout << "[main] Episode finished with duration " << episode_duration_s
              << "s. Waiting for threads to stop saving." << std::endl;

    // stop saving data
    server.stop_saving_data();
    while (server.is_saving_data()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    std::cout << "[main] All threads have stopped saving data." << std::endl;

    std::cout << "[main] Data has been saved. Next:\n";
    std::cout << "[main]    to quit: Ctrl+C\n";
    std::cout << "[main]    to continue:\n";
    std::cout << "[main]      1. Move the robot to a neutral pose.\n";
    std::cout << "[main]      2. Press 'b' on external keyboard, then release "
                 "the robot for force calibration.\n";
    wait_for_ext_key(ext_kbd_fd, EXT_KEY_B);
    std::cout << "[main]: Continuing to next episode." << std::endl;
  }
  // join the threads
  server.join_threads();
  if (ext_kbd_fd != -1) close(ext_kbd_fd);

  std::cout << "[main]: Threads have joined. Exiting." << std::endl;
  return 0;
}
