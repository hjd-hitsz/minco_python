
import rospy
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point

def write_path_marker(path,
					  frame_id="map",
					  ns="path",
					  marker_id=0,
					  rgba=(1.0, 0.0, 0.0, 1.0),
					  width=0.1,
					  marker_type=Marker.LINE_STRIP,
					  action=Marker.ADD):
	marker = Marker()
	marker.header.frame_id = frame_id
	marker.header.stamp = rospy.Time.now()
	marker.ns = ns
	marker.id = marker_id
	marker.type = marker_type
	marker.action = action
	marker.scale.x = width
	marker.color.r = rgba[0]
	marker.color.g = rgba[1]
	marker.color.b = rgba[2]
	marker.color.a = rgba[3]
	marker.points = [Point(x=p[0], y=p[1], z=p[2]) for p in path]
	return marker