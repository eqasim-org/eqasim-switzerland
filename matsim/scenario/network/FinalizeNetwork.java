import org.eqasim.core.scenario.preparation.AdjustLinkLength;
import org.matsim.core.network.NetworkUtils;
import org.matsim.core.network.io.NetworkWriter;

/** Apply the configured runtime's preparation rules for the shared physical network. */
public class FinalizeNetwork {
    public static void main(String[] args) {
        if (args.length != 2) throw new IllegalArgumentException("Expected input and output network paths");
        var network = NetworkUtils.readNetwork(args[0]);
        new AdjustLinkLength().run(network);
        new NetworkWriter(network).write(args[1]);
    }
}
