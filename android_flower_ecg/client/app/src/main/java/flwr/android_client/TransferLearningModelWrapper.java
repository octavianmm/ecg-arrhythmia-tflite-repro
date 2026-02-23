package flwr.android_client;

import android.content.Context;
import android.os.ConditionVariable;
import android.util.Pair;

import java.io.Closeable;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Future;

import org.tensorflow.lite.examples.transfer.api.AssetModelLoader;
import org.tensorflow.lite.examples.transfer.api.TransferLearningModel;
import org.tensorflow.lite.examples.transfer.api.TransferLearningModel.LossConsumer;
import org.tensorflow.lite.examples.transfer.api.TransferLearningModel.Prediction;

/**
 * App-layer wrapper for {@link TransferLearningModel}.
 *
 * <p>This wrapper allows running training continuously, using start/stop API, in contrast to
 * the run-once API of {@link TransferLearningModel}.
 */
public class TransferLearningModelWrapper implements Closeable {

    // Fused sample layout: derivative ECG (64) + RR features (4).
    public static final int SAMPLE_FLOATS = 68;
    public static final String[] CLASS_NAMES = {"N", "SVEB", "VEB"};

    private final TransferLearningModel model;
    private final ConditionVariable shouldTrain = new ConditionVariable();
    private volatile LossConsumer lossConsumer;

    TransferLearningModelWrapper(Context context) {
        model =
                new TransferLearningModel(
                        new AssetModelLoader(context, "model"),
                        Arrays.asList(CLASS_NAMES));
    }

    public void train(int epochs) {
        new Thread(() -> {
            shouldTrain.block();
            try {
                model.train(epochs, lossConsumer).get();
            } catch (ExecutionException e) {
                throw new RuntimeException("Exception occurred during model training", e.getCause());
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }).start();
    }

    // This method is thread-safe.
    public Future<Void> addSample(float[] sample, String className, Boolean isTraining) {
        return model.addSample(sample, className, isTraining);
    }

    public Pair<Float, Float> calculateTestStatistics() {
        return model.getTestStatistics();
    }

    // This method is thread-safe, but blocking.
    public Prediction[] predict(float[] sample) {
        return model.predict(sample);
    }

    public int getTrainBatchSize() {
        return model.getTrainBatchSize();
    }

    /**
     * Start training the model continuously until {@link #disableTraining()} is called.
     *
     * @param lossConsumer callback that the loss values will be passed to.
     */
    public void enableTraining(LossConsumer lossConsumer) {
        this.lossConsumer = lossConsumer;
        shouldTrain.open();
    }

    public int getSize_Training() {
        return model.getSize_Training();
    }

    public int getSize_Testing() {
        return model.getSize_Testing();
    }

    public ByteBuffer[] getParameters() {
        return model.getParameters();
    }

    public void updateParameters(ByteBuffer[] newParams) {
        model.updateParameters(newParams);
    }

    /** Stops training the model. */
    public void disableTraining() {
        shouldTrain.close();
    }

    /** Frees all model resources and shuts down all background threads. */
    public void close() {
        model.close();
    }
}
