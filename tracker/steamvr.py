"""Send camera-relative tracked poses to the local OpenVR driver."""
import socket
import struct
import time

import numpy as np
from scipy.spatial.transform import Rotation


class RoomAlignment:
    """Freeze camera-to-iVRy transform after a stable front-marker observation."""
    def __init__(self):
        self.system = None
        self.retry = 0.
        self.reset()

    def reset(self):
        self.transform = None
        self.samples = []
        self.anchor_samples = []
        self.status = "Hold headset still; show ID 1, 2 or 3"

    def observe(self, head, timestamp):
        if head is None:
            if self.transform is not None:
                self.anchor_samples.clear()
                return
            self.status = "Show headset ID 1, 2 or 3 to camera"
            if self.samples and timestamp - self.samples[-1][0] > .2:
                self.samples.clear()
            return
        import openvr
        try:
            if self.system is None:
                if time.monotonic() < self.retry:
                    return
                self.retry = time.monotonic() + 2
                self.system = openvr.init(openvr.VRApplication_Background)
            pose = self.system.getDeviceToAbsoluteTrackingPose(
                openvr.TrackingUniverseRawAndUncalibrated, 0, 1)[0]
            if not (pose.bDeviceIsConnected and pose.bPoseIsValid):
                self.samples.clear()
                self.status = "Waiting for valid HMD pose"
                return
            hmd = np.asarray(pose.mDeviceToAbsoluteTracking.m)
        except openvr.OpenVRError:
            self.system = None
            self.samples.clear()
            self.status = "Waiting for SteamVR and iVRy"
            return
        if self.transform is None:
            self.add_sample(head, hmd, timestamp)
        else:
            self.update_anchor(head, hmd, timestamp)

    def update_anchor(self, head, hmd, timestamp):
        # iVRy may track only orientation. Keep the hands relative to the
        # current optical eye centre when the wearer changes position.
        rotation, previous_offset = self.transform
        eye = np.asarray(head["position"]).reshape(3) - .075 * head["R"][:, 2]
        offset = hmd[:, 3] - rotation @ eye
        if self.anchor_samples and timestamp - self.anchor_samples[-1][0] > .2:
            self.anchor_samples.clear()
        if self.anchor_samples and timestamp <= self.anchor_samples[-1][0]:
            return
        self.anchor_samples.append((timestamp,offset))
        self.anchor_samples = self.anchor_samples[-3:]
        if len(self.anchor_samples) == 3:
            target = np.median([p for _,p in self.anchor_samples],axis=0)
            residual = target-previous_offset
            dt = timestamp-self.anchor_samples[-2][0]
            tau = .09 if head.get('multi') or 1 in head.get('ids',()) else .14
            # Damp small shifts shared by both hands. Still follow a large
            # relocation once it has support from the three-frame median.
            gain = 1. if np.linalg.norm(residual) > .05 else -np.expm1(-dt/tau)
            self.transform = rotation, previous_offset+gain*residual

    def add_sample(self, head, hmd, timestamp):
        marker_r = head["R"]
        eye = np.asarray(head["position"]).reshape(3) - .075 * marker_r[:, 2]
        rotation = hmd[:, :3] @ (marker_r @ np.diag([-1., 1., -1.])).T
        offset = hmd[:, 3] - rotation @ eye
        if self.samples:
            start, r0, t0 = self.samples[0]
            angle = Rotation.from_matrix(r0.T @ rotation).magnitude()
            if timestamp-self.samples[-1][0] > .2 or angle > np.deg2rad(5) or np.linalg.norm(t0-offset) > .06:
                self.samples.clear()
        self.samples.append((timestamp, rotation, offset))
        self.status = "Aligning: hold still"
        if len(self.samples) >= 8 and timestamp-self.samples[0][0] >= .6:
            mean_r = Rotation.from_matrix([r for _,r,_ in self.samples]).mean().as_matrix()
            self.transform = mean_r, np.median([t for _,_,t in self.samples], axis=0)
            self.status = "Room aligned (V: realign)"

class SteamVRPublisher:
    def __init__(self, align=False):
        self.room = RoomAlignment() if align else None
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setblocking(False)

    def publish(self, item):
        packet = bytearray(b"J6D2")
        # Keep slot zero reserved for compatibility with the session pose CSV.
        poses = [None]
        # Cube +Y points from shoulder end to grip, +Z out of the button face.
        # OpenVR -Z points along the grip toward the shoulder buttons.
        cube_from_grip = np.array([[-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])
        for side in ("left", "right"):
            pose = item["poses"][side]
            poses.append((pose["joycon_position"], pose["R"] @ cube_from_grip)
                         if pose.get("joycon_position_valid") and pose["rotation_valid"] else None)
        basis = np.diag([1., -1., -1.])
        offset = np.zeros(3)
        if self.room:
            if self.room.transform is None:
                poses = [None] * 3
            else:
                basis, offset = self.room.transform
        for pose in poses:
            values = (0, 0., 0., 0., 0., 0., 0., 1.)
            if pose is not None:
                position, rotation = pose
                # Local axes retain the physical marker/body convention.
                values = (1, *(basis @ np.asarray(position).reshape(3) + offset),
                          *Rotation.from_matrix(basis @ rotation).as_quat())
            packet.extend(struct.pack("<I7f", *values))
        for side in ("left", "right"):
            packet.extend(struct.pack("<I2f", *item.get("controls", {}).get(side, (0, 0., 0.))))
        try:
            self.socket.sendto(packet, ("127.0.0.1", 29761))
        except (BlockingIOError, ConnectionResetError):
            return packet, False
        return packet, True
