import cv2

def list_available_cameras(max_tested=5):
    """Checks and lists available camera indexes."""
    available_cameras = []
    for index in range(max_tested):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            # Try to grab a frame to confirm it works
            ret, frame = cap.read()
            if ret:
                print(f"Camera found at index: {index}")
                available_cameras.append(index)
        cap.release()

    if not available_cameras:
        print("No functional cameras detected.")
    return available_cameras


def list_basler_cameras():
    """Lists Basler/GenICam devices visible over the pylon transport layer.

    These are USB3 Vision cameras, not UVC webcams, so they never show up
    via cv2.VideoCapture -- they need to be enumerated separately here.
    """
    try:
        from pypylon import pylon
    except ImportError:
        print("pypylon not installed -- skipping Basler device scan (pip install pypylon).")
        return []

    devices = pylon.TlFactory.GetInstance().EnumerateDevices()
    if not devices:
        print("No Basler cameras detected.")
    for device in devices:
        print(f"Basler camera found: {device.GetModelName()} (serial {device.GetSerialNumber()})")
    return list(devices)


if __name__ == "__main__":
    list_available_cameras()
    list_basler_cameras()