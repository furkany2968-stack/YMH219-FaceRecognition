using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using OpenCvSharp;
using OpenCvSharp.Face;

class Program
{
    static readonly string[] TargetFolders = { "Ronaldo", "Messi" };

    static void Main()
    {
        string cascadePath = ResolvePath("haarcascade_frontalface_default.xml");
        if (!File.Exists(cascadePath))
        {
            Console.WriteLine("Hata: 'haarcascade_frontalface_default.xml' dosyasi bulunamadi.");
            return;
        }

        using var faceCascade = new CascadeClassifier(cascadePath);
        if (faceCascade.Empty())
        {
            Console.WriteLine("Hata: Cascade dosyasi yuklenemedi. Dosyanin gecerli XML oldugundan emin olun.");
            return;
        }

        using var recognizer = LBPHFaceRecognizer.Create();
        var labelToName = new Dictionary<int, string>();

        bool isTrained = TrainRecognizer(faceCascade, recognizer, labelToName);

        Console.WriteLine(isTrained
            ? $"Model egitildi ({string.Join(", ", labelToName.Values)}). Kamera baslatiliyor..."
            : "Egitim icin hic yuz bulunamadi. Sadece yuz algilama modu calisacak.");

        using var capture = new VideoCapture(0);
        if (!capture.IsOpened())
        {
            Console.WriteLine("Hata: Kamera acilamadi.");
            return;
        }

        Console.WriteLine("Cikmak icin kamera penceresi aktifken ESC tusuna basin.");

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
                minSize: new Size(50, 50));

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

                    // LBPH'de dusuk deger daha yuksek benzerlik demektir.
                    // Yanlis kisiyi taniyorsa 80.0 degerini 65.0'e dusur; hic tanimiyorsa 95.0'e cikar.
                    if (confidence < 80.0 && labelToName.TryGetValue(predictedLabel, out string? name))
                    {
                        displayText = $"{name} ({confidence:F1})";
                        boxColor = name == "Ronaldo" ? Scalar.DeepSkyBlue : Scalar.LimeGreen;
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

            Cv2.ImShow("Ronaldo / Messi Yuz Tanima", frame);

            if (Cv2.WaitKey(1) == 27) // ESC
                break;
        }

        Cv2.DestroyAllWindows();
    }

    static bool TrainRecognizer(
        CascadeClassifier faceCascade,
        LBPHFaceRecognizer recognizer,
        Dictionary<int, string> labelToName)
    {
        var trainingImages = new List<Mat>();
        var trainingLabels = new List<int>();
        string[] validExtensions = { ".jpg", ".jpeg", ".png", ".bmp" };

        try
        {
            int currentLabel = 0;

            foreach (string personName in TargetFolders)
            {
                string personDir = ResolvePath(personName);
                if (!Directory.Exists(personDir))
                {
                    Console.WriteLine($"Uyari: '{personName}' klasoru bulunamadi.");
                    continue;
                }

                int addedCount = 0;
                var imageFiles = Directory.GetFiles(personDir)
                    .Where(f => validExtensions.Contains(Path.GetExtension(f).ToLowerInvariant()));

                foreach (string imageFile in imageFiles)
                {
                    using var img = Cv2.ImRead(imageFile, ImreadModes.Grayscale);
                    if (img.Empty())
                    {
                        Console.WriteLine($"Okunamadi: {personName}/{Path.GetFileName(imageFile)}");
                        continue;
                    }

                    Cv2.EqualizeHist(img, img);

                    Rect[] faces = faceCascade.DetectMultiScale(
                        image: img,
                        scaleFactor: 1.1,
                        minNeighbors: 4,
                        minSize: new Size(30, 30));

                    if (faces.Length == 0)
                    {
                        Console.WriteLine($"Yuz bulunamadi: {personName}/{Path.GetFileName(imageFile)}");
                        continue;
                    }

                    Rect largestFace = faces.OrderByDescending(r => r.Width * r.Height).First();
                    using var faceRoi = new Mat(img, largestFace);
                    var resized = new Mat();
                    Cv2.Resize(faceRoi, resized, new Size(200, 200));

                    trainingImages.Add(resized);
                    trainingLabels.Add(currentLabel);
                    addedCount++;
                }

                Console.WriteLine($"{personName}: {addedCount} yuz egitime eklendi.");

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

    static string ResolvePath(string relativePath)
    {
        string inBaseDir = Path.Combine(AppContext.BaseDirectory, relativePath);
        if (File.Exists(inBaseDir) || Directory.Exists(inBaseDir))
            return inBaseDir;

        return relativePath;
    }
}
