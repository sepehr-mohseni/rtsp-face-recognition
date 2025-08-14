# RTSP Face Recognition System

A real-time face recognition system that can process RTSP video streams and local camera feeds. The system detects faces, stores them in a database, and provides interactive face recognition with caching for optimal performance.

## Features

- **Real-time Face Detection**: Process video streams from RTSP sources or local cameras
- **Face Recognition**: Identify and track known faces with configurable recognition threshold
- **Database Storage**: SQLite database for persistent face data storage
- **Intelligent Caching**: Memory cache with automatic refresh to optimize performance
- **Interactive Interface**: Click on detected faces for additional actions
- **Performance Monitoring**: Built-in FPS tracking and system statistics
- **Event Management**: Scheduled tasks for cache refresh and statistics logging
- **Configurable Settings**: Environment-based configuration for easy deployment

## Requirements

- Python 3.7+
- OpenCV
- dlib
- face_recognition library
- NumPy

## Installation

1. Clone the repository:
```bash
git clone https://github.com/sepehr-mohseni/rtsp-face-recognition.git
cd rtsp-face-recognition
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the root directory to configure your settings:
```env
CAMERA_SOURCE=0  # Use 0 for webcam or RTSP URL for IP cameras
FACE_RECOGNITION_THRESHOLD=0.45
DETECTION_SCALE=0.25
SKIP_FRAMES=2
```

## Usage

### Basic Usage

Run the main application:
```bash
python main.py
```

### Camera Sources

- **Local Camera**: Set `CAMERA_SOURCE=0` (or appropriate device number)
- **RTSP Stream**: Set `CAMERA_SOURCE=rtsp://username:password@ip:port/stream`
- **Video File**: Set `CAMERA_SOURCE=/path/to/video/file.mp4`

### Controls

- **Q** or **ESC**: Quit the application
- **Left Click**: Click on detected faces for additional actions
- **Real-time Display**: View live video feed with face detection overlays

## Configuration

The system can be configured through environment variables in the `.env` file:

| Variable | Description | Default |
|----------|-------------|---------|
| `CAMERA_SOURCE` | Video source (camera index, RTSP URL, or file path) | `0` |
| `FACE_RECOGNITION_THRESHOLD` | Recognition confidence threshold (0.0-1.0) | `0.45` |
| `DETECTION_SCALE` | Frame scale factor for detection (improves performance) | `0.25` |
| `SKIP_FRAMES` | Number of frames to skip between detections | `2` |

## Project Structure

```
rtsp-face-recognition/
├── main.py                 # Main application entry point
├── requirements.txt        # Python dependencies
├── src/
│   ├── __init__.py
│   ├── constants.py        # Configuration constants
│   ├── database.py         # Database operations
│   ├── events.py           # Event management system
│   ├── face_recognizer.py  # Face recognition logic
│   ├── logging_config.py   # Logging configuration
│   └── video_stream.py     # Video stream handling
├── data/                   # Database files (auto-created)
└── logs/                   # Log files (auto-created)
```

## Performance Optimization

The system includes several performance optimizations:

- **Frame Skipping**: Process every Nth frame to reduce computational load
- **Scale Reduction**: Detect faces on scaled-down frames
- **Memory Caching**: Cache face encodings to avoid repeated database queries
- **Threaded Video Stream**: Separate thread for video capture
- **Event-driven Architecture**: Scheduled tasks for maintenance operations

## Database

The system uses SQLite for face data storage. The database automatically:
- Stores face encodings and metadata
- Provides fast lookup capabilities
- Handles concurrent access safely
- Maintains statistics and performance metrics

## Logging

Comprehensive logging is implemented with:
- Configurable log levels
- File-based logging with rotation
- Performance metrics logging
- Error tracking and debugging information

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Author

**Sepehr Mohseni**
- Email: isepehrmohseni@gmail.com
- GitHub: [@sepehr-mohseni](https://github.com/sepehr-mohseni)

## Acknowledgments

- Built with [face_recognition](https://github.com/ageitgey/face_recognition) library
- Uses [OpenCV](https://opencv.org/) for computer vision operations
- [dlib](http://dlib.net/) for machine learning algorithms

## Troubleshooting

### Common Issues

1. **Camera not detected**: Ensure your camera is properly connected and not being used by another application
2. **RTSP connection issues**: Verify the RTSP URL, credentials, and network connectivity
3. **Poor recognition accuracy**: Adjust the `FACE_RECOGNITION_THRESHOLD` value
4. **Performance issues**: Increase `SKIP_FRAMES` or reduce `DETECTION_SCALE`

### System Requirements

- Minimum 4GB RAM recommended
- CPU with good single-thread performance
- Compatible webcam or access to RTSP streams
- Python 3.7+ with pip

For additional support, please open an issue on the GitHub repository.
