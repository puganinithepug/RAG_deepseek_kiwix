#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#!/usr/bin/env python
# coding: utf-8

# In[ ]:

import subprocess
import time
import requests
import sys
import glob


class KiwixServer:
    def __init__(self, port: int = 8080, library_path: str = "/*.zim"):
        self.port = port
        self.library_path = library_path
        self.process = None
        self.base_url = f"http://localhost:{port}"

    def start(self):
        """Start the Kiwix server"""
        try:
            print(f"Starting Kiwix server on port {self.port}...")
            zim_files = glob.glob(self.library_path)  # Expands the wildcard
            self.process = subprocess.Popen(
                ["kiwix-serve", "--port", str(self.port)] + zim_files,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )

            # Wait for server to be ready
            print("Waiting for server to start...")
            self._wait_for_server()
            print(f"✓ Kiwix server started successfully at {self.base_url}")
            return True

        except FileNotFoundError:
            print("✗ Error: 'kiwix-serve' command not found. Install Kiwix first.")
            return False
        except Exception as e:
            print(f"✗ Error starting Kiwix server: {e}")
            return False

    def _wait_for_server(self, max_retries: int = 10, retry_delay: int = 1):
        """Wait for the server to be ready by checking the health endpoint"""
        for attempt in range(max_retries):
            try:
                response = requests.get(self.base_url, timeout=2)
                if response.status_code == 200:
                    return True
            except requests.ConnectionError:
                pass

            print(f"  Waiting... (attempt {attempt + 1}/{max_retries})")
            time.sleep(retry_delay)

        raise TimeoutError(f"Kiwix server did not start within {max_retries * retry_delay} seconds")

    def stop(self):
        """Stop the Kiwix server"""
        if self.process:
            print("Stopping Kiwix server...")
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
                print("✓ Kiwix server stopped")
            except subprocess.TimeoutExpired:
                print("✗ Server did not stop gracefully, killing process...")
                self.process.kill()
                self.process.wait()

    def is_running(self) -> bool:
        """Check if the server is running"""
        if not self.process:
            return False
        return self.process.poll() is None

    def get_status(self) -> dict:
        """Get server status"""
        try:
            response = requests.get(self.base_url, timeout=2)
            return {
                "running": True,
                "url": self.base_url,
                "status_code": response.status_code
            }
        except:
            return {
                "running": False,
                "url": self.base_url,
                "status_code": None
            }


# Usage Example
if __name__ == "__main__":
    server = KiwixServer(port=8080, library_path="/mnt/f/library/*.zim")

    try:
        # Start the server
        if server.start():
            print("\nServer is running. Press Ctrl+C to stop.\n")

            # Keep the server running
            while True:
                time.sleep(1)

    except KeyboardInterrupt:
        print("\n\nReceived interrupt signal...")
        server.stop()
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}")
        server.stop()
        sys.exit(1)


