"""
Fixed Path Drone Demo
Flies the drone through the tunnel using predefined waypoints (no ML).
Perfect for presentations and demonstrations.
"""

import airsim
import time
import numpy as np

class FixedPathDemo:
    def __init__(self, vehicle_name="SimpleFlight", speed=3.0):
        """
        Initialize the demo with AirSim connection
        
        Args:
            vehicle_name: Name of the vehicle in AirSim
            speed: Flight speed in m/s (default: 3.0 for smooth demo)
        """
        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()
        self.vehicle_name = vehicle_name
        self.speed = speed
        
        print(f"✓ Connected to AirSim")
        print(f"  Vehicle: {vehicle_name}")
        print(f"  Speed: {speed} m/s")
    
    def setup_drone(self):
        """Enable API control and arm the drone"""
        print("\n📡 Setting up drone...")
        self.client.enableApiControl(True, self.vehicle_name)
        self.client.armDisarm(True, self.vehicle_name)
        print("✓ Drone armed and ready")
    
    def takeoff(self):
        """Takeoff to initial altitude"""
        print("\n🚁 Taking off...")
        self.client.takeoffAsync(vehicle_name=self.vehicle_name).join()
        time.sleep(2)
        print("✓ Airborne")
    
    def create_waypoint_path(self):
        """
        Create a smooth waypoint path through the complex tunnel.
        
        Tunnel obstacles (in sequence):
        1. Vertical rod (~5m) - navigate around it by going RIGHT
        2. Horizontal rod (~10m) - adjust altitude slightly
        3. Window (25m) - precise passage through opening
        4. Curved walls (35-40m) - follow the curve
        
        Returns:
            List of (x, y, z) waypoints
        """
        waypoints = [
            # Start: Position at beginning of tunnel
            (0.0, 0.0, -1.5),
            
            # Initial forward
            (0.0, 2.5, -1.5),
            
            # OBSTACLE 1: Vertical rod at ~5m
            # Navigate FAR to the right to completely avoid it
            (0.8, 4.5, -1.5),    # Start moving right
            (1.3, 6.0, -1.5),    # Well past vertical rod (right side)
            (1.2, 8.0, -1.5),    # Continue right path
            
            # OBSTACLE 2: Horizontal rod at ~10m  
            # Adjust altitude and return to center
            (0.8, 10.0, -1.3),   # Slight altitude change
            (0.4, 12.0, -1.5),   # Moving back to center
            (0.0, 14.0, -1.5),   # Centered after rods
            
            # Clear section: 15-25m (approaching window)
            (0.0, 18.0, -1.5),
            (0.0, 20.0, -1.5),
            (0.0, 22.0, -1.5),
            
            # OBSTACLE 3: Window at 25m
            # Precise approach with LOWER altitude to pass through opening
            (0.0, 24.0, -1.2),   # Window approach (LOWER altitude)
            (0.0, 25.0, -1.2),   # At window (LOWER altitude)
            (0.0, 26.0, -1.5),   # Through window (back to normal altitude)
            (0.0, 28.0, -1.5),   # Past window
            
            # Transition to curved section
            (0.0, 32.0, -1.5),
            
            # OBSTACLE 4: Curved walls (35-43m range)
            # MORE RIGHT starting at 38m
            (0.0, 35.0, -1.5),    # Centered
            (-0.3, 37.5, -1.5),   # Start right
            (-1.5, 40.0, -1.5),   # MAX RIGHT
            (0.0, 43.5, -1.5),    # Back to center
            
            # Final straightaway
            (0.0, 42.0, -1.5),    # Back to center
            (0.0, 55.0, -1.5)     # Goal at 55m
        ]
        
        return waypoints
    
    def fly_to_waypoint(self, x, y, z, label=""):
        """
        Fly to a specific waypoint
        
        Args:
            x, y, z: Target coordinates
            label: Description for logging
        """
        print(f"  → Flying to ({x:.1f}, {y:.1f}, {z:.1f}) {label}")
        
        # Use moveToPositionAsync for smooth movement
        self.client.moveToPositionAsync(
            x, y, z, 
            velocity=self.speed,
            timeout_sec=30,
            vehicle_name=self.vehicle_name
        ).join()
        
        # Brief pause at each waypoint for stability
        time.sleep(0.5)
    
    def fly_path(self, waypoints):
        """
        Fly through all waypoints in sequence
        
        Args:
            waypoints: List of (x, y, z) tuples
        """
        print(f"\n🛫 Starting flight through {len(waypoints)} waypoints...")
        print("="*60)
        
        start_time = time.time()
        
        for i, (x, y, z) in enumerate(waypoints):
            # Create descriptive labels based on actual obstacles
            if y < 5:
                label = "START"
            elif 5 <= y < 15:
                label = "RODS SECTION (avoiding vertical & horizontal)"
            elif 15 <= y < 24:
                label = "CLEAR PATH"
            elif 24 <= y < 27:
                label = "WINDOW PASSAGE 🎯"
            elif 27 <= y < 35:
                label = "POST-WINDOW"
            elif 35 <= y < 40:
                label = "CURVED WALLS (following curve)"
            else:
                label = "GOAL REACHED �"
            
            self.fly_to_waypoint(x, y, z, label=label)
        
        elapsed = time.time() - start_time
        print("="*60)
        print(f"✓ Flight complete in {elapsed:.1f} seconds")
    
    def hover(self, duration=3.0):
        """Hover in place for demonstration"""
        print(f"\n⏸️  Hovering for {duration}s...")
        self.client.hoverAsync(vehicle_name=self.vehicle_name).join()
        time.sleep(duration)
    
    def land(self):
        """Land the drone safely"""
        print("\n🛬 Landing...")
        self.client.landAsync(vehicle_name=self.vehicle_name).join()
        time.sleep(2)
        print("✓ Landed safely")
    
    def cleanup(self):
        """Disarm and release control"""
        print("\n🔌 Cleaning up...")
        self.client.armDisarm(False, self.vehicle_name)
        self.client.enableApiControl(False, self.vehicle_name)
        print("✓ Cleanup complete")
    
    def run_demo(self):
        """
        Run the complete demonstration
        """
        try:
            # Setup
            self.setup_drone()
            self.takeoff()
            
            # Create and fly the path
            waypoints = self.create_waypoint_path()
            self.fly_path(waypoints)
            
            # Hover at goal for effect
            self.hover(duration=3.0)
            
        except Exception as e:
            print(f"\n❌ Error during flight: {e}")
            import traceback
            traceback.print_exc()
        
        finally:
            # Always cleanup
            try:
                self.land()
                self.cleanup()
            except:
                pass


def main():
    """Main entry point"""
    print("\n" + "="*60)
    print("FIXED PATH DEMO - DRONE TUNNEL NAVIGATION")
    print("="*60)
    print("\nThis demo flies the drone through a predefined path")
    print("including passing through the window obstacle.")
    print("\nNo machine learning - just smooth waypoint navigation!")
    print("="*60)
    
    # Configuration
    SPEED = 3.0  # m/s - adjust for faster/slower demo
    VEHICLE_NAME = "SimpleFlight"
    
    # Run the demo
    demo = FixedPathDemo(vehicle_name=VEHICLE_NAME, speed=SPEED)
    demo.run_demo()
    
    print("\n" + "="*60)
    print("DEMO COMPLETE!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
