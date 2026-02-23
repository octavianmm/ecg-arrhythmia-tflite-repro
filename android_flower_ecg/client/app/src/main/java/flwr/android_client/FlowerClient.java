package flwr.android_client;

import android.content.Context;
import android.os.ConditionVariable;
import android.util.Log;
import android.util.Pair;

import androidx.lifecycle.MutableLiveData;

import java.io.BufferedInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.concurrent.ExecutionException;

public class FlowerClient {

    private final TransferLearningModelWrapper tlModel;
    private final MutableLiveData<Float> lastLoss = new MutableLiveData<>();
    private final Context context;
    private final ConditionVariable isTraining = new ConditionVariable();
    private static final String TAG = "Flower";
    private int local_epochs = 1;

    public FlowerClient(Context context) {
        this.tlModel = new TransferLearningModelWrapper(context);
        this.context = context;
    }

    public ByteBuffer[] getWeights() {
        return tlModel.getParameters();
    }

    public Pair<ByteBuffer[], Integer> fit(ByteBuffer[] weights, int epochs) {

        this.local_epochs = epochs;
        tlModel.updateParameters(weights);
        isTraining.close();
        tlModel.train(this.local_epochs);
        tlModel.enableTraining((epoch, loss) -> setLastLoss(epoch, loss));
        Log.e(TAG ,  "Training enabled. Local Epochs = " + this.local_epochs);
        isTraining.block();
        return Pair.create(getWeights(), tlModel.getSize_Training());
    }

    public Pair<Pair<Float, Float>, Integer> evaluate(ByteBuffer[] weights) {
        tlModel.updateParameters(weights);
        tlModel.disableTraining();
        return Pair.create(tlModel.calculateTestStatistics(), tlModel.getSize_Testing());
    }

    public void setLastLoss(int epoch, float newLoss) {
        if (epoch == this.local_epochs - 1) {
            Log.e(TAG, "Training finished after epoch = " + epoch);
            lastLoss.postValue(newLoss);
            tlModel.disableTraining();
            isTraining.open();
        }
    }

    public void loadData(int device_id) {
        int partitionId = device_id - 1;
        try {
            loadPartition(partitionId, true);
            loadPartition(partitionId, false);
        } catch (IOException ex) {
            throw new RuntimeException("Failed to load ECG partition assets", ex);
        }
    }

    private void loadPartition(int partitionId, boolean isTraining) throws IOException {
        String split = isTraining ? "train" : "test";
        String assetPath = "data/partition_" + partitionId + "_" + split + ".bin";

        byte[] bytes = readAssetBytes(assetPath);
        ByteBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);

        if (buffer.remaining() < 8) {
            throw new IOException("Invalid partition file header: " + assetPath);
        }

        int numSamples = buffer.getInt();
        int sampleLen = buffer.getInt();
        if (sampleLen != TransferLearningModelWrapper.SAMPLE_FLOATS) {
            throw new IOException(
                    "Unexpected sample length in " + assetPath + ": " + sampleLen
                            + " expected=" + TransferLearningModelWrapper.SAMPLE_FLOATS);
        }

        for (int sampleIdx = 0; sampleIdx < numSamples; sampleIdx++) {
            float[] sample = new float[sampleLen];
            for (int i = 0; i < sampleLen; i++) {
                if (buffer.remaining() < 4) {
                    throw new IOException("Unexpected EOF while reading sample values from " + assetPath);
                }
                sample[i] = buffer.getFloat();
            }

            if (buffer.remaining() < 4) {
                throw new IOException("Unexpected EOF while reading class index from " + assetPath);
            }
            int classIdx = buffer.getInt();
            if (classIdx < 0 || classIdx >= TransferLearningModelWrapper.CLASS_NAMES.length) {
                throw new IOException("Invalid class index " + classIdx + " in " + assetPath);
            }
            String className = TransferLearningModelWrapper.CLASS_NAMES[classIdx];

            try {
                tlModel.addSample(sample, className, isTraining).get();
            } catch (ExecutionException e) {
                throw new RuntimeException("Failed to add ECG sample to model", e.getCause());
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted while loading partition", e);
            }
        }

        Log.i(TAG, "Loaded " + numSamples + " " + split + " samples from " + assetPath);
    }

    private byte[] readAssetBytes(String assetPath) throws IOException {
        try (InputStream input = new BufferedInputStream(this.context.getAssets().open(assetPath));
             ByteArrayOutputStream output = new ByteArrayOutputStream()) {
            byte[] chunk = new byte[8192];
            int read;
            while ((read = input.read(chunk)) != -1) {
                output.write(chunk, 0, read);
            }
            return output.toByteArray();
        }
    }

    public void writeStringToFile(Context context, String fileName, String content) {
        try {
            File directory = context.getExternalFilesDir(null);

            if (directory != null) {
                File file = new File(directory, fileName);
                boolean fileExists = file.exists();
                FileWriter writer = new FileWriter(file, true);

                if (fileExists && file.length() > 0) {
                    writer.append("\n");
                }

                writer.append(content);
                writer.close();
            }
        } catch (IOException e) {
            e.printStackTrace();
        }
    }
}
