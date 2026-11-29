using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using OpenCvSharp;
using OpenCvSharp.Face;

class Program
{
    static void Main()
    {
        string cascadePath = "haarcascade_frontalface_default.xml";
        string datasetPath = "dataset";

        if (!File.Exists(cascadePath))
        {
            Console.WriteLine($"Hata: '{cascadePath}' dosyasi bulunamadi.");
            return;
        }

        using var faceCascade = new CascadeClassifier(cascadePath);
        using var recognizer = LBPHFaceRecognizer.Create();

        var labelToName = new Dictionary<int, string>();
        bool isTrained = TrainRecognizer(datasetPath, faceCascade, recognizer, labelToName);

        Console.WriteLine(isTrained
            ? $"Model {labelToName.Count} kisi ile egitildi. Kamera baslatiliyor..."
            : "Egitim verisi bulunamadi. Sadece yuz algilama modu calisacak.");

        using var capture = new VideoCapture(0);
        if (!capture.IsOpened())
        {
            Console.WriteLine("Hata: Kamera acilamadi.");
            return;
        }

        Console.WriteLine("Cikmak icin pencere aktifken ESC tusuna basin.");

        while (true)
        {
            using var frame = new Mat();
            capture.Read(frame);
            if (frame.Empty())
                break;

            using var gray = new Mat();
            Cv2.CvtColor(frame, gray, ColorConversionCodes.BGR2GRAY);
            Cv2.EqualizeHist(gray, gray);

            Rect[] faces = faceCascade.DetectMultiScale(
                image: gray,
                scaleFactor: 1.1,
                minNeighbors: 5,
                minSize: new Size(60, 60));

            foreach (Rect face in faces)
            {
                string displayText = "Yuz";
                Scalar boxColor = Scalar.LimeGreen;

                if (isTrained)
                {
                    using var faceRoi = new Mat(gray, face);
                    using var resizedFace = new Mat();
                    Cv2.Resize(faceRoi, resizedFace, new Size(200, 200));

                    recognizer.Predict(resizedFace, out int predictedLabel, out double confidence);

                    // LBPH'de dusuk confidence degeri daha yuksek benzerlik anlamina gelir.
                    if (confidence < 70.0 && labelToName.TryGetValue(predictedLabel, out string? name))
                    {
                        displayText = $"{name} ({confidence:F1})";
                        boxColor = Scalar.LimeGreen;
                    }
                    else
                    {
                        displayText = $"Bilinmeyen ({confidence:F1})";
                        boxColor = Scalar.Red;
                    }
                }

                Cv2.Rectangle(frame, face, boxColor, 2);

                int textY = Math.Max(face.Y - 10, 20);
                Cv2.PutText(
                    img: frame,
                    text: displayText,
                    org: new Point(face.X, textY),
                    fontFace: HersheyFonts.HersheySimplex,
                    fontScale: 0.7,
                    color: boxColor,
                    thickness: 2);
            }

            Cv2.ImShow("OpenCV Yuz Tanima", frame);

            if (Cv2.WaitKey(1) == 27) // ESC tusu
                break;
        }

        Cv2.DestroyAllWindows();
    }

    static bool TrainRecognizer(
        string datasetPath,
        CascadeClassifier faceCascade,
        LBPHFaceRecognizer recognizer,
        Dictionary<int, string> labelToName)
    {
        if (!Directory.Exists(datasetPath))
            return false;

        var trainingImages = new List<Mat>();
        var trainingLabels = new List<int>();
        string[] validExtensions = { ".jpg", ".jpeg", ".png", ".bmp" };

        try
        {
            string[] personDirs = Directory.GetDirectories(datasetPath);
            int currentLabel = 0;

            foreach (string personDir in personDirs)
            {
                string personName = Path.GetFileName(personDir);
                int addedCount = 0;

                var imageFiles = Directory.GetFiles(personDir)
                    .Where(f => validExtensions.Contains(Path.GetExtension(f).ToLowerInvariant()));

                foreach (string imageFile in imageFiles)
                {
                    using var img = Cv2.ImRead(imageFile, ImreadModes.Grayscale);
                    if (img.Empty())
                        continue;

                    Cv2.EqualizeHist(img, img);

                    Rect[] faces = faceCascade.DetectMultiScale(
                        image: img,
                        scaleFactor: 1.1,
                        minNeighbors: 5,
                        minSize: new Size(50, 50));

                    if (faces.Length == 0)
                        continue;

                    // Fotograftaki en buyuk yuzu secip egitim setine ekle
                    Rect largestFace = faces.OrderByDescending(r => r.Width * r.Height).First();
                    using var faceRoi = new Mat(img, largestFace);
                    var resized = new Mat();
                    Cv2.Resize(faceRoi, resized, new Size(200, 200));

                    trainingImages.Add(resized);
                    trainingLabels.Add(currentLabel);
                    addedCount++;
                }

                if (addedCount > 0)
                {
                    labelToName[currentLabel] = personName;
                    currentLabel++;
                }
            }

            if (trainingImages.Count == 0)
                return false;

            recognizer.Train(trainingImages, trainingLabels);
            return true;
        }
        finally
        {
            foreach (var mat in trainingImages)
                mat.Dispose();
        }
    }
}
