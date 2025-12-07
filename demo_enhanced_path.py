"""
Enhanced Fixed Path Demo with Recording Support
Includes options for slower/faster flight, camera settings, and recording.
"""

import airsim
import time
import numpy as np
import argparse

class EnhancedFixedPathDemo:
    def __init__(self, vehicle_name="SimpleFlight", speed=3.0, smooth=True, record=False):
        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()
        self.vehicle_name = vehicle_name
        self.speed = speed
        self.smooth = smooth
        self.record = record
        
        print(f"✓ Connected to AirSim")
        print(f"  Speed: {speed} m/s")
        print(f"  Smooth mode: {smooth}")
        print(f"  Recording: {record}")
    
    def setup_drone(self):
        print("\n📡 Setting up drone...")
        self.client.enableApiControl(True, self.vehicle_name)
        self.client.armDisarm(True, self.vehicle_name)
        print("✓ Drone armed and ready")
    
    def start_recording(self):
        """Start AirSim recording"""
        if self.record:
            try:
                self.client.startRecording()
                print("🎥 Recording started - check AirSim documents folder for output")
            except:
                print("⚠️  Recording not available - check AirSim settings.json")
                self.record = False  # Disable recording for rest of flight
    
    def stop_recording(self):
        """Stop AirSim recording"""
        if self.record:
            try:
                self.client.stopRecording()
                print("⏹️  Recording stopped")
            except:
                # Recording API might not be available in all AirSim versions
                pass
    
    def takeoff(self):
        print("\n🚁 Taking off...")
        self.client.takeoffAsync(vehicle_name=self.vehicle_name).join()
        
        # Move to starting altitude smoothly
        self.client.moveToZAsync(-1.5, velocity=1.5, timeout_sec=5, 
                                 vehicle_name=self.vehicle_name).join()
        time.sleep(1)
        print("✓ At starting altitude")
    
    def create_smooth_path(self):
        """
        Create a very smooth path with more intermediate waypoints
        """
        waypoints = []
        
        # Start - move gradually
        waypoints.append((0.0, 0.0, -1.5))
        waypoints.append((0.0, 2.0, -1.5))
        
        # OBSTACLE 1: Vertical rod at ~5m
        waypoints.append((0.5, 4.0, -1.5))
        waypoints.append((1.2, 5.5, -1.5))
        waypoints.append((1.2, 7.0, -1.5))
        
        # OBSTACLE 2: Horizontal rod at ~10m  
        waypoints.append((0.8, 9.0, -1.3))
        waypoints.append((0.5, 11.0, -1.5))
        waypoints.append((0.2, 13.0, -1.5))
        waypoints.append((0.0, 15.0, -1.5))
        
        # Clear section: 15-24m
        for y in np.linspace(17, 23, 4):
            waypoints.append((0.0, y, -1.5))
        
        # OBSTACLE 3: Window at 25m - LOWER altitude
        waypoints.append((0.0, 24.0, -1.2))
        waypoints.append((0.0, 24.5, -1.2))
        waypoints.append((0.0, 25.0, -1.2))
        waypoints.append((0.0, 25.5, -1.2))
        waypoints.append((0.0, 26.5, -1.5))
        
        # Post-window to curved section
        for y in np.linspace(28, 33, 4):
            waypoints.append((0.0, y, -1.5))
        
        # OBSTACLE 4: Curved walls - MORE RIGHT starting at 38m
        waypoints.append((0.0, 35.0, -1.5))
        waypoints.append((0.0, 36.0, -1.5))
        waypoints.append((-0.3, 37.5, -1.5))
        waypoints.append((-0.8, 38.5, -1.5))
        waypoints.append((-1.4, 39.5, -1.5))
        waypoints.append((-1.6, 40.5, -1.5))
        waypoints.append((-1.3, 41.5, -1.5))
        waypoints.append((-0.7, 42.5, -1.5))
        waypoints.append((0.0, 43.5, -1.5))
        
        # Final straightaway to goal - STRAIGHT from 45m to 55m
        waypoints.append((0.0, 45.0, -1.5))
        waypoints.append((0.0, 48.0, -1.5))
        waypoints.append((0.0, 51.0, -1.5))
        waypoints.append((0.0, 54.0, -1.5))
        waypoints.append((0.0, 55.0, -1.5))
        
        return waypoints
    
    def create_fast_path(self):
        """Faster path with fewer waypoints"""
        return [
            (0.0, 0.0, -1.5),
            (1.2, 6.0, -1.5),
            (0.5, 11.0, -1.5),
            (0.0, 16.0, -1.5),
            (0.0, 24.0, -1.2),
            (0.0, 25.5, -1.2),
            (0.0, 32.0, -1.5),
            (-0.3, 37.5, -1.5),
            (-1.5, 40.0, -1.5),
            (0.0, 55.0, -1.5),
        ]
    
    def fly_path(self, waypoints):
        print(f"\n🛫 Starting flight through {len(waypoints)} waypoints...")
        print("="*60)
        
        start_time = time.time()
        total_distance = 0
        
        for i, (x, y, z) in enumerate(waypoints):
            if i > 0:
                prev_x, prev_y, prev_z = waypoints[i-1]
                dist = np.sqrt((x-prev_x)**2 + (y-prev_y)**2 + (z-prev_z)**2)
                total_distance += dist
            
            progress = (i + 1) / len(waypoints) * 100
            
            if y < 5:
                label, emoji = "START", "📍"
            elif 5 <= y < 15:
                label, emoji = "RODS (V+H)", "🚧"
            elif 15 <= y < 24:
                label, emoji = "CLEAR PATH", "✓"
            elif 24 <= y < 27:
                label, emoji = "WINDOW", "🎯"
            elif 27 <= y < 35:
                label, emoji = "POST-WINDOW", "✓"
            elif 35 <= y < 40:
                label, emoji = "CURVED WALLS", "↪️"
            else:
                label, emoji = "GOAL", "🏆"
            
            print(f"  [{progress:3.0f}%] {emoji} ({x:.1f}, {y:.1f}, {z:.1f}) - {label}")
            
            self.client.moveToPositionAsync(
                x, y, z,
                velocity=self.speed,
                timeout_sec=30,
                vehicle_name=self.vehicle_name
            ).join()
            
            time.sleep(0.2 if self.smooth else 0.5)
        
        elapsed = time.time() - start_time
        avg_speed = total_distance / elapsed if elapsed > 0 else 0
        
        print("="*60)
        print(f"✓ Flight complete!")
        print(f"  Time: {elapsed:.1f}s")
        print(f"  Distance: {total_distance:.1f}m")
        print(f"  Avg Speed: {avg_speed:.2f} m/s")
    
    def hover(self, duration=3.0):
        print(f"\n⏸️  Hovering at goal for {duration}s...")
        self.client.hoverAsync(vehicle_name=self.vehicle_name).join()
        time.sleep(duration)
    
    def land(self):
        print("\n🛬 Landing...")
        self.client.landAsync(vehicle_name=self.vehicle_name).join()
        time.sleep(2)
        print("✓ Landed safely")
    
    def cleanup(self):
        print("\n🔌 Cleaning up...")
        self.client.armDisarm(False, self.vehicle_name)
        self.client.enableApiControl(False, self.vehicle_name)
        print("✓ Cleanup complete")
    
    def run_demo(self):
        try:
            self.setup_drone()
            self.takeoff()
            self.start_recording()
            
            if self.smooth:
                waypoints = self.create_smooth_path()
            else:
                waypoints = self.create_fast_path()
            
            self.fly_path(waypoints)
            self.hover(duration=2.0)
            
        except KeyboardInterrupt:
            print("\n\n⚠️  Demo interrupted by user")
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.stop_recording()
            try:
                self.land()
                self.cleanup()
            except:
                pass


def main():
    parser = argparse.ArgumentParser(description='Fixed Path Drone Demo')
    parser.add_argument('--speed', type=float, default=3.0, 
                       help='Flight speed in m/s (default: 3.0)')
    parser.add_argument('--fast', action='store_true',
                       help='Use faster path with fewer waypoints')
    parser.add_argument('--record', action='store_true',
                       help='Enable AirSim recording (30 FPS, 720p)')
    parser.add_argument('--fps', type=int, default=30, choices=[20, 30, 60],
                       help='Recording frame rate (default: 30)')
    parser.add_argument('--vehicle', type=str, default='SimpleFlight',
                       help='Vehicle name in AirSim')
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("  FIXED PATH DEMO - TUNNEL NAVIGATION")
    print("="*60)
    print("\n  Perfect for presentations and demonstrations!")
    print("  No ML - just smooth predefined waypoints\n")
    print("="*60)
    
    demo = EnhancedFixedPathDemo(
        vehicle_name=args.vehicle,
        speed=args.speed,
        smooth=not args.fast,
        record=args.record
    )
    
    demo.run_demo()
    
    print("\n" + "="*60)
    print("  DEMO COMPLETE!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
